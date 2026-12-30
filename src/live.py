"""Lower sel/stochastic.sel through sel2metal's symbolic-autodiff SSA IR.

    SEL2METAL=/path/to/sel2metal python src/live.py

Writes the committed kernels, so running or testing ofinance needs no compiler:
  viewer/stochastic.sel.mjs   float64 JavaScript
  viewer/stochastic.wgsl.mjs  float32 WGSL (the kernels the GPU paths use)
  src/_stochastic_gen.py      float64 NumPy
and the shared number tables (scrambled-Sobol directions, erfc Chebyshev series):
  viewer/tables.mjs, src/_tables_gen.py
"""
from __future__ import annotations

import math
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
GREEKS = ["", "S", "S S", "sigma", "T", "r", "S sigma", "sigma sigma"]    # PV, Delta, Gamma, Vega, dT, Rho, Vanna, Volga

# (kernel, law, parameters, derivatives): "" is the law itself, "S sigma" is '[sigma] '[S] of it.
# A list of laws makes one kernel with the derivatives of each in turn.
B: list[tuple[str, list[tuple[str, str, list[str]]], str]] = []


def bundle(name: str, params: str, *members: tuple[str, str, list[str]]) -> None:
    clash = {"var", "let", "in", "new", "lambda", "fn", "loop"} & set(params.split())
    assert not clash, f"{name}: {clash} is a reserved word in one of the three languages"
    B.append((name, list(members), params))


def one(name: str, params: str, derivs: list[str]) -> None:
    bundle(name, params, (name, params, derivs))


one("gbm_step", "S r q sigma dt z", ["", "S", "r", "q", "sigma", "dt"])
one("gbm_mil_step", "S r q sigma dt z", ["", "S", "r", "q", "sigma", "dt"])
SECOND = ["", "S", "sigma", "S S", "S sigma", "sigma sigma"]
bundle("cev_tan", "S r q sigma beta Sref dt z", ("cev_step", "S r q sigma beta Sref dt z", SECOND))
one("cev_step", "S r q sigma beta Sref dt z", ["", "S", "r", "q", "sigma", "beta", "dt"])
ZERO = "S r q sigma beta Sref dt z lo l h beta0 a0 a1 a2 a3 b0 b1 b2 b3 da db"
one("cev_w", "S r q sigma beta Sref dt", [""])
bundle("cev_zero", ZERO, ("cev_zero", ZERO, [""]))
bundle("cev_zero_d", ZERO, ("cev_zero", ZERO, ["", "S", "r", "q", "sigma", "beta", "dt"]))
bundle("cev_zero_tan", ZERO, ("cev_zero", ZERO, SECOND))
HS, HV = "S v r q dt z", "v kappa theta xi rho dt z zp"
bundle("heston_step", "S v r q kappa theta xi rho dt z zp",
       ("heston_S", HS, ["", "S", "v", "r", "q", "dt"]), ("heston_v", HV, ["", "v", "kappa", "theta", "xi", "rho", "dt"]))
one("qe_step", "v kappa theta xi dt z", [""])
bundle("qe_given_v", "v vn r q kappa theta xi rho dt", ("qe_mean", "v vn r q kappa theta xi rho dt", [""]), ("qe_var", "v vn rho dt", [""]))
one("qe_logS", "v vn r q kappa theta xi rho dt z", [""])
one("merton_comp", "lam muj sigj", ["", "lam", "muj", "sigj"])
one("kou_comp", "lam p eta1 eta2", ["", "lam"])
one("merton_under", "y muj sigj", [""])
one("kou_under", "y p eta1 eta2", [""])
one("merton_beyond", "y muj sigj side", [""])
one("kou_beyond", "y eta1 eta2 side", [""])
one("merton_J", "n muj sigj zj", ["", "muj", "sigj"])
one("jump_step", "S r q sigma comp dt z J", ["", "S", "r", "q", "sigma", "comp", "dt", "J"])
bundle("sabr_step", "F a beta nu rho dt z za",
       ("sabr_F", "F a beta nu rho dt z za", [""]), ("sabr_a", "a nu dt za", [""]))
one("sabr_x", "S Sref beta", [""])
one("sabr_S", "x Sref beta", [""])
one("sabr_tv", "a an F beta dt", [""])
OU = "kappa sigma dt"
bundle("ou_step", "x kappa theta sigma dt", ("ou_mean", "x kappa theta dt", [""]), ("ou_sd", OU, [""]),
       ("ou_Imean", "x kappa theta dt", [""]), ("ou_Ivar", OU, [""]), ("ou_cov", OU, [""]))
one("hw_shift", "t f0 kappa sigma", ["", "sigma"])
bundle("milstein", "S sigma beta Sref v xi",
       ("cev_mil", "S sigma beta Sref", [""]), ("cir_mil", "v xi", [""]), ("gbm_mil", "S sigma", [""]),
       ("cev_sig", "S sigma beta Sref", ["", "S"]), ("cir_sig", "v xi", ["", "v"]), ("sabr_mil", "S sigma beta", [""]), ("sabr_sig", "S sigma beta", ["", "S"]))
bundle("ou_gen", "x kappa theta sigma", ("ou_mu", "x kappa theta", [""]), ("ou_a", "sigma", ["", "sigma"]))
bundle("cir_gen", "x kappa theta sigma", ("ou_mu", "x kappa theta", [""]), ("var_a", "x sigma", ["", "sigma"]))
bundle("var_gen", "v kappa theta xi", ("ou_mu", "v kappa theta", [""]), ("var_a", "v xi", [""]))
bundle("ito", "S mu sig", ("ito_log", "S mu sig", [""]), ("ito_square", "S mu sig", [""]))
bundle("logx_gbm", "S r q sigma", ("logx_gbm_mu", "S r q sigma", ["", "sigma", "r"]), ("logx_gbm_a", "S sigma", ["", "sigma"]))
bundle("logx_cev", "S r q sigma beta Sref",
       ("logx_cev_mu", "S r q sigma beta Sref", ["", "sigma", "r"]), ("logx_cev_a", "S sigma beta Sref", ["", "sigma"]))
one("bridge_surv", "a b B side tv", ["", "a", "b", "tv"])
one("bridge_ext", "a b side tv u", ["", "a", "b", "tv"])
one("lr_logp", "S0 S1 r q sigma dt B side", ["", "S0", "S0 S0", "sigma", "sigma sigma", "S0 sigma", "r", "dt"])
TAN = "St S0 r q sigma t"
bundle("gbm_tan", TAN, ("tan_S0", TAN, ["", "S0", "sigma"]), ("tan_sigma", TAN, ["", "S0", "sigma"]))
one("bs", "S K T r q sigma phi", [*GREEKS, "K", "K K"])
bundle("bs_pd", "S K T r q sigma phi", ("bs", "S K T r q sigma phi", ["", "S"]))
bundle("bs_pv", "S K T r q sigma phi", ("bs", "S K T r q sigma phi", ["", "sigma", "sigma sigma"]))
one("bs_digital", "S K T r q sigma phi", GREEKS)
one("cev_last", "S K dt r q sigma beta Sref phi", SECOND)
one("cev_last_digital", "S K dt r q sigma beta Sref phi", SECOND)
one("bs_fk", "S K T r q sigma phi", [""])
one("rr", "S K T r q sigma H R phi eta ca cb cc cd ce cf", GREEKS)
one("geo_asian", "S K T r q sigma phi M", GREEKS)
one("look_fixed", "S K T r q sigma phi", GREEKS)
one("look_float", "S T r q sigma phi", GREEKS)
one("margrabe", "S1 S2 T q1 q2 s1 s2 rho", ["", "S1", "S2", "s1", "s2", "rho", "T"])
one("vasicek_zcb", "r0 kappa theta sigma T", ["", "r0", "r0 r0", "sigma", "T"])
one("cir_zcb", "r0 kappa theta sigma T", ["", "r0", "r0 r0", "sigma", "T"])
one("bond_option", "PT PU K kappa sigma T tau phi", ["", "PT", "PU", "sigma"])
one("hagan", "K F T alpha beta rho nu", ["", "alpha", "rho", "nu", "F", "K", "T", "F F"])
SVI = "k a b rho m s"
bundle("svi", SVI, ("svi_w", SVI, ["", "a", "b", "rho", "m", "s", "k", "k k"]), ("svi_g", SVI, [""]))
one("sabr_w", "k T F alpha beta rho nu", ["", "k", "k k", "T"])
one("locvar", "k w wk wkk wT", [""])
one("smile_density", "k w g", [""])
one("durrleman", "k w wk wkk", [""])
one("dupire_c", "K r q C CT CK CKK", [""])
HL = "S K T r q v0 kappa theta xi rho u"
one("heston_lewis", HL, ["", "S", "S S", "v0", "T", "r", "S v0", "v0 v0", "kappa", "theta", "xi", "rho", "K", "K K"])
bundle("heston_lewis_fit", HL, ("heston_lewis", HL, ["", "v0", "kappa", "theta", "xi", "rho"]))
one("merton_lewis", "S K T r q sigma lam muj sigj u", [*GREEKS, "K", "K K", "lam", "muj", "sigj"])
one("kou_lewis", "S K T r q sigma lam p eta1 eta2 u", [*GREEKS, "K", "K K", "lam"])
bundle("fp_heston", "v kappa theta xi rho", ("fp_y_mu", "v kappa theta xi rho", [""]), ("fp_y_a", "v rho", [""]))

# Volatility meshes. `chosen` lowers a line lv_x = @[x: [n]] share of the .sel by reverse mode: the share's value, then its gradient
# in the arguments named, all from one backward pass.
CHOSEN: dict[str, tuple[str, list[str]]] = {}


def chosen(name: str, params: str, grads: str) -> None:
    CHOSEN[name] = (params, grads.split())
    bundle(name, params)


LV = "kl k0 kr s"
one("lv_vol", "ua ub uc ud fx ft", [""])
one("lv_row", f"nl n0 nr cl c0 cr {LV} dt th", ["nl", "n0", "nr", "cl", "c0", "cr"])
chosen("lv_step", "z nl n0 nr cl c0 cr kl k0 kr ua ub uc ud fx ft dt th", "ua ub uc ud")
one("lv_error", "c k T iv", [""])
chosen("lv_misfit", "c k T iv w", "c")
chosen("lv_rough", "ul u0 ur un hl hr wb wt ws wm", "ul u0 ur un")
one("slv_s", "fl f0 fr kl k0 kr v L", ["fl", "f0", "fr"])
one("slv_x", "a b c d kl k0 kr vl v vr L xi rho", ["a"])
one("slv_v", "fl f0 fr hl hr v kappa theta xi", ["fl", "f0", "fr"])
one("slv_end", "f0 f1 h v kappa theta", ["f0", "f1"])
chosen("slv_step", "z fl f0 fr y a b c d kl k0 kr vl v vr ua ub uc ud fx ft xi rho", "ua ub uc ud")

ON_GPU = {"gbm_step", "cev_step", "cev_w", "cev_zero", "qe_step", "qe_logS", "jump_step", "sabr_step", "ou_step"}


def find_sel2metal() -> str:
    named = [os.environ.get("SEL2METAL"), shutil.which("sel2metal"), str(ROOT.parent / "sel2metal" / "build" / "sel2metal")]
    for path in named:
        if path and pathlib.Path(path).exists():
            return path
    raise SystemExit("Set SEL2METAL=/path/to/sel2metal.")


# `sel2metal ir` prints six significant digits. These are put back in full; any other constant that may have lost
# digits stops the build, so a kernel is never quietly good to 1e-6 only.
FULL = {"3.14159": math.pi, "6.28318": 2 * math.pi, "1.41421": math.sqrt(2), "1.12838": 2 / math.sqrt(math.pi)}


def constant(text: str) -> float:
    if text.lstrip("-") in FULL:
        return math.copysign(FULL[text.lstrip("-")], float(text))
    if len(re.sub(r"e.*|[-.]", "", text).strip("0")) >= 6:
        raise SystemExit(f"constant {text} may be rounded: write it in sel/stochastic.sel as a ratio of short numbers")
    return float(text)


def read_ir(text: str, params: list[str]) -> tuple[list[tuple[str, str, list[str]]], str]:
    """The forward graph as (register, op, arguments), with the slices of the input read as parameter names."""
    body, names = [], {}
    lines = iter(text.splitlines())
    for s in lines:
        if s.startswith("; target ") and "(forward)" in s:
            break
    for s in map(str.strip, lines):
        if s.startswith("outputs:"):
            first = re.search(r"%(\d+)", s)[1]
            return body, names.get(first, "%" + first)
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*(\w+)(.*)$", s)
        if not m:
            continue
        reg, op, rest = m.groups()
        args = re.findall(r"%(\d+)", rest)
        if op == "Input":
            names[reg] = "*"
        elif op == "Slice":
            names[reg] = params[int(re.search(r"axis=0,\s*(\d+)\.\.", rest)[1])]
        elif op in ("Reshape", "Broadcast"):
            names[reg] = params[0] if names.get(args[0]) == "*" else names.get(args[0], "%" + args[0])
        elif op == "Const":
            body.append(("%" + reg, op, [repr(constant(re.search(r"\[([^\]]+)\]", rest)[1].strip()))]))
        else:
            body.append(("%" + reg, op, [names.get(a, "%" + a) for a in args]))
    raise SystemExit("no forward graph in the IR:\n" + text[:800])


def read_vjp(text: str, params: list[str], grads: list[str]) -> tuple[list[tuple[str, str, list[str]]], list[str]]:
    """The value and the reverse-mode gradient of a selection over one vector, taken apart into scalars."""
    body, parts, blank, inside = [], {}, set(), False
    for s in map(str.strip, text.splitlines()):
        if s.startswith("; target "):
            inside = "(value + VJP grad)" in s
        if not inside:
            continue
        if s.startswith("outputs:"):
            value, _, grad = re.findall(r"%\d+", s)
            return body, parts[value] + [parts[grad][params.index(g)] for g in grads]
        m = re.match(r"(%\d+)\s*:\s*([^=]+)=\s*(\w+)(.*)$", s)
        if not m:
            continue
        reg, shape, op, rest = m.groups()
        shape = shape.strip()
        n = 1 if shape == "()" else int(re.fullmatch(r"\[(\d+)\]", shape)[1])
        used = re.findall(r"%\d+", rest)
        assert op == "Concat" or not blank & set(used), f"{op} uses a constant that the IR does not print"
        args = [parts[a] for a in used]
        if op == "Param":
            assert n == len(params), f"the selection chooses {n} numbers and live.py names {len(params)}"
            parts[reg] = list(params)
        elif op == "Slice":
            a, b = map(int, re.search(r"axis=0,\s*(\d+)\.\.(\d+)", rest).groups())
            parts[reg] = args[0][a:b]
        elif op in ("Reshape", "Broadcast"):
            parts[reg] = args[0] * (n // len(args[0]))
        elif op == "Concat":
            parts[reg] = [x for a in args for x in a]
        elif op == "Const" and "[" not in rest:    # over four numbers long: the zeros around the gradient of a slice
            blank.add(reg)
            parts[reg] = [f"{reg}_{i}" for i in range(n)]
            body += [(r, op, ["0.0"]) for r in parts[reg]]
        elif op == "Const":
            given = [repr(constant(c.strip())) for c in re.search(r"\[([^\]]+)\]", rest)[1].split(",")]
            parts[reg] = [f"{reg}_{i}" for i in range(n)]
            body += [(r, op, [c]) for r, c in zip(parts[reg], given * (n // len(given)))]
        elif op in JS:
            parts[reg] = [f"{reg}_{i}" for i in range(n)]
            body += [(r, op, [a[i % len(a)] for a in args]) for i, r in enumerate(parts[reg])]
        else:
            raise SystemExit(f"the gradient uses {op}, which live.py cannot take apart")
    raise SystemExit("no reverse-mode graph in the IR:\n" + text[:800])


def simplify(body, outs):
    """Common subexpressions once, multiplications by 0 and 1 gone, unused registers dropped."""
    first, same, value, kept = {}, {}, {}, []
    for dst, op, args in body:
        args = args if op == "Const" else [same.get(a, a) for a in args]
        if op in ("Mul", "Add") and args[1] < args[0]:
            args = args[::-1]
        c = [value.get(a) for a in args] if op != "Const" else []
        alias = None
        if op == "Mul" and 1.0 in c:
            alias = args[1 - c.index(1.0)]
        elif op in ("Add", "Sub") and c[1] == 0.0:
            alias = args[0]
        elif op == "Add" and c[0] == 0.0:
            alias = args[1]
        elif op == "Sub" and c[0] == 0.0:
            op, args = "Neg", args[1:]
        elif op == "Mul" and 0.0 in c:
            alias = args[c.index(0.0)]
        same[dst] = alias or first.setdefault((op, *args), dst)
        if same[dst] == dst:
            kept.append((dst, op, args))
            if op == "Const":
                value[dst] = float(args[0])
    outs = [same.get(o, o) for o in outs]
    need, live = set(outs), []
    for dst, op, args in reversed(kept):
        if dst in need:
            need.update(args)
            live.append((dst, op, args))
    return live[::-1], outs, value


CMP = {"CmpLt": "<", "CmpLe": "<=", "CmpGt": ">", "CmpGe": ">="}
JS = {"Add": "{0} + {1}", "Sub": "{0} - {1}", "Mul": "{0} * {1}", "Div": "{0} / {1}", "Neg": "-{0}", "Exp": "Math.exp({0})",
      "Log": "Math.log({0})", "Sqrt": "Math.sqrt({0})", "Sin": "Math.sin({0})", "Cos": "Math.cos({0})", "Erf": "erf({0})",
      "Atan2": "Math.atan2({0}, {1})", "Abs": "Math.abs({0})", "MinElem": "Math.min({0}, {1})", "MaxElem": "Math.max({0}, {1})",
      "Where": "{0} !== 0 ? {1} : {2}", "CmpEq": "{0} === {1} ? 1 : 0", "Sign": "Math.sign({0})",
      **{k: f"{{0}} {v} {{1}} ? 1 : 0" for k, v in CMP.items()}}
GL = {**JS, "Exp": "exp({0})", "Log": "log({0})", "Sqrt": "sqrt({0})", "Sin": "sin({0})", "Cos": "cos({0})", "Atan2": "atan2({0}, {1})",
      "Abs": "abs({0})", "MinElem": "min({0}, {1})", "MaxElem": "max({0}, {1})", "Where": "select({2}, {1}, {0} != 0.0)",
      "CmpEq": "f32({0} == {1})", "Sign": "sign({0})", **{k: f"f32({{0}} {v} {{1}})" for k, v in CMP.items()}}
PY = {**{k: v.replace("Math.", "np.") for k, v in JS.items()}, "Atan2": "np.arctan2({0}, {1})", "MinElem": "np.minimum({0}, {1})",
      "MaxElem": "np.maximum({0}, {1})", "Where": "np.where({0} != 0, {1}, {2})", "CmpEq": "np.where({0} == {1}, 1.0, 0.0)",
      **{k: f"np.where({{0}} {v} {{1}}, 1.0, 0.0)" for k, v in CMP.items()}}


def f32(v: float) -> str:
    v = max(-3e38, min(3e38, v)) if v == 0 or abs(v) > 1.2e-38 else math.copysign(1.2e-38, v)
    s = repr(float(np.float32(v)))
    return s if re.search(r"[.e]", s) else s + ".0"


def lower(name, members, params, sel, s2m, tmp):
    plist = params.split()
    body, outs = [], []
    if name in CHOSEN:
        (tmp / "p.sel").write_text(sel)
        got = subprocess.run([s2m, "ir", str(tmp / "p.sel"), name], text=True, capture_output=True)
        if got.returncode:
            raise SystemExit(f"{name}: {got.stderr or got.stdout}")
        return simplify(*read_vjp(got.stdout, plist, CHOSEN[name][1]))
    for law, sub, derivs in members:
        lp = sub.split()
        for d in derivs:
            text, fn = sel, law
            for v in d.split():    # '[v] of what is there so far, under a new name
                text += f"\n{fn}__{v}({', '.join(lp)}) = '[{v}] {fn}({', '.join(lp)})"
                fn += f"__{v}"
            text += f"\nprobe_out = {fn}({', '.join(f'p_in[{plist.index(p)}]' for p in lp)})\n"
            (tmp / "p.sel").write_text(text)
            got = subprocess.run([s2m, "ir", str(tmp / "p.sel"), "probe_out", "--data", str(tmp / f"{len(plist)}.npz")], text=True, capture_output=True)
            if got.returncode:
                raise SystemExit(f"{name}: {fn}: {got.stderr or got.stdout}")
            part, out = read_ir(got.stdout, plist)
            k = len(outs)
            tag = lambda r: f"{r}_{k}" if re.fullmatch(r"%\d+", r) else r
            body += [(tag(a), op, args if op == "Const" else [tag(x) for x in args]) for a, op, args in part]
            outs.append(tag(out))
    return simplify(body, outs)


def emit(name, params, body, outs, const, table, style):
    """Write a kernel out, with constants inlined and registers renumbered."""
    num = f32 if style == "wgsl" else repr
    new = {d: f"t{i}" for i, d in enumerate(d for d, op, _ in body if op != "Const")}
    ref = lambda a: (f"({num(const[a])})" if const[a] < 0 else num(const[a])) if a in const else new.get(a, a)
    rows = [(new[d], table[op].format(*map(ref, args))) for d, op, args in body if op != "Const"]
    outs, p = [ref(o) for o in outs], params.split()
    if style == "js":
        return "\n".join([f"export function {name}({', '.join(p)}) {{", *(f"  const {d} = {e};" for d, e in rows), f"  return [{', '.join(outs)}];", "}"])
    if style == "wgsl":
        return "\n".join([f"fn {name}({', '.join(a + ': f32' for a in p)}) -> array<f32, {len(outs)}> {{", *(f"  let {d} = {e};" for d, e in rows),
                          f"  return array<f32, {len(outs)}>({', '.join(outs)});", "}"])
    return "\n".join([f"def {name}({', '.join(p)}):", *(f"    {d} = {e}" for d, e in rows), f"    return ({', '.join(outs)},)"])


def tables() -> None:
    """Sobol direction numbers (Joe and Kuo's, as SciPy ships them) and erfc(x) = t exp(-x^2 + series(t)), t = 2/(2+x)."""
    from numpy.polynomial import chebyshev
    from scipy.special import erfcx
    from scipy.stats import qmc
    v = np.asarray(qmc.Sobol(64, scramble=False, bits=32)._sv, dtype=np.uint64)[:, :32]
    t = np.cos(np.pi * (np.arange(200) + 0.5) / 200)
    x = 4 / (t + 1) - 2
    c = chebyshev.chebfit(t, np.log(erfcx(x) * (2 + x) / 2), 30)
    note = "Generated by src/live.py. Sobol directions: S. Joe and F. Y. Kuo (2008), via SciPy."
    rows = [[int(b) for b in r] for r in v]
    (ROOT / "viewer" / "tables.mjs").write_text(
        f"// {note}\nexport const SOBOL = new Uint32Array([\n" + "".join("  " + ", ".join(map(str, r)) + ",\n" for r in rows)
        + "]);\nexport const ERFC = [" + ", ".join(repr(float(a)) for a in c) + "];\n")
    (ROOT / "src" / "_tables_gen.py").write_text(
        f"# {note}\nSOBOL = [\n" + "".join("    [" + ", ".join(map(str, r)) + "],\n" for r in rows) + "]\n")


def main() -> None:
    s2m, sel = find_sel2metal(), (ROOT / "sel" / "stochastic.sel").read_text()
    note = "Generated from sel/stochastic.sel by src/live.py through sel2metal. Do not edit: edit the .sel and run it again."
    js, gl, py = [], [], []
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        for n in {len(p.split()) for _, _, p in B}:
            np.savez(tmp / f"{n}.npz", p_in=np.linspace(0.31, 0.83, n))
        for name, members, params in B:
            body, outs, const = lower(name, members, params, sel, s2m, tmp)
            js.append(emit(name, params, body, outs, const, JS, "js"))
            py.append(emit(name, params, body, outs, const, PY, "py"))
            if name in ON_GPU:
                gl.append(emit(name, params, body, outs, const, GL, "wgsl"))
            print(f"  {name:18s}{len(outs):3d} outputs {len(body):5d} operations")
    (ROOT / "viewer" / "stochastic.sel.mjs").write_text(f"// {note}\nimport {{erf}} from './special.mjs';\n\n" + "\n\n".join(js) + "\n")
    (ROOT / "viewer" / "stochastic.wgsl.mjs").write_text(f"// {note}\nexport default /* wgsl */ `\n" + "\n\n".join(gl) + "\n`;\n")
    (ROOT / "src" / "_stochastic_gen.py").write_text(f"# {note}\nimport numpy as np\nfrom scipy.special import erf\n\n\n" + "\n\n\n".join(py) + "\n")
    tables()


if __name__ == "__main__":
    main()
