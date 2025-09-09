#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QSM: Quantum State Machine (research prototype, final+)
------------------------------------------------------

Features:
- Symbolic relation solver (directional rewrite rules from `algebra { ... | relations }`).
- Qudit (d-level) support: Xd(d), Zd(d), Id(d); `qudit d`, `state s = initd(|k>, d)`.
- Oscillator algebras: a(N), adag(N), Nop(N); `oscillator N`; coherent states.
- Normal ordering for oscillator polynomials: `operator O = normal_order(<expr>, N)`.
- General depolarizing channel for arbitrary dimension: `depolarizeD(p, D)`.
- Built-in qubit channels: depolarize(p, n_qubits), amplitude_damp(gamma, n_qubits).
- Expectation values: `expect v = expect(state, OperatorExpr)`.
- Five-qubit [[5,1,3]] recovery demo.

Quality-of-life:
- Bare tokens use defaults: `Xd`, `Zd`, `Id` use current `qudit d`; `a`, `adag`, `Nop` use current `oscillator N`.
- 'I' in operator expressions is scalar identity (auto-promotes to required dim).
- **NEW**: `unitary(<op-or-expr>)` accepts either a defined name *or any operator expression*.
- **NEW**: `kraus({K1, K2, ...})` accepts names *or expressions* for each Kraus op.

License: MIT
Author: Matthew A Combatti - Simulanics Technologies.
"""

from __future__ import annotations

import re
import sys
import math
import cmath
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Union

import numpy as np

# -------------------------
# Linear algebra utilities
# -------------------------

def is_close(a: float, b: float, tol: float=1e-9) -> bool:
    return abs(a-b) <= tol

def dagger(M: np.ndarray) -> np.ndarray:
    return M.conj().T

def is_hermitian(M: np.ndarray, tol: float=1e-9) -> bool:
    return np.allclose(M, dagger(M), atol=tol)

def is_unitary(U: np.ndarray, tol: float=1e-9) -> bool:
    n = U.shape[0]
    return np.allclose(U @ dagger(U), np.eye(n), atol=tol)

def kron(*ops: np.ndarray) -> np.ndarray:
    out = np.array([[1.0]], dtype=complex)
    for op in ops:
        out = np.kron(out, op)
    return out

def dim_from_matrix(M: np.ndarray) -> int:
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("Operator must be a square matrix.")
    return M.shape[0]

def projector_from_eigen(A: np.ndarray, eigval: float, tol: float=1e-10) -> np.ndarray:
    w, V = np.linalg.eigh(A)
    select = np.where(np.abs(w - eigval) <= tol)[0]
    if len(select) == 0:
        return np.zeros_like(A, dtype=complex)
    P = np.zeros_like(A, dtype=complex)
    for idx in select:
        v = V[:, idx:idx+1]
        P += v @ v.conj().T
    return P

def normalize_density(rho: np.ndarray) -> np.ndarray:
    tr = np.trace(rho).real
    if tr <= 0:
        raise ValueError("Invalid density; non-positive trace.")
    return rho / tr

# -------------------------
# Built-in qubit gates
# -------------------------

I2 = np.array([[1,0],[0,1]], dtype=complex)
X  = np.array([[0,1],[1,0]], dtype=complex)
Y  = np.array([[0,-1j],[1j,0]], dtype=complex)
Z  = np.array([[1,0],[0,-1]], dtype=complex)
H  = (1/np.sqrt(2)) * np.array([[1, 1],[1,-1]], dtype=complex)
S  = np.array([[1,0],[0,1j]], dtype=complex)
T  = np.array([[1,0],[0, cmath.exp(1j*math.pi/4)]], dtype=complex)

CNOT = np.array([[1,0,0,0],
                 [0,1,0,0],
                 [0,0,0,1],
                 [0,0,1,0]], dtype=complex)

def RX(theta: float) -> np.ndarray:
    return cmath.cos(theta/2)*I2 - 1j*cmath.sin(theta/2)*X

def RY(theta: float) -> np.ndarray:
    return cmath.cos(theta/2)*I2 - 1j*cmath.sin(theta/2)*Y

def RZ(theta: float) -> np.ndarray:
    return cmath.cos(theta/2)*I2 - 1j*cmath.sin(theta/2)*Z

# -------------------------
# Qudit (d-level) helpers
# -------------------------

def Id(d: int) -> np.ndarray:
    return np.eye(d, dtype=complex)

def Xd(d: int) -> np.ndarray:
    M = np.zeros((d,d), dtype=complex)
    for k in range(d):
        M[(k+1)%d, k] = 1.0
    return M

def Zd(d: int) -> np.ndarray:
    w = cmath.exp(2j*math.pi/d)
    return np.diag([w**k for k in range(d)]).astype(complex)

# -------------------------
# Oscillator (ladder) helpers with cutoff N
# -------------------------

def ladder_a(N: int) -> np.ndarray:
    # lowers |n> -> sqrt(n) |n-1>, n >= 1
    a = np.zeros((N,N), dtype=complex)
    for n in range(1, N):
        a[n-1, n] = math.sqrt(n)
    return a

def ladder_adag(N: int) -> np.ndarray:
    return ladder_a(N).conj().T

def number_op(N: int) -> np.ndarray:
    return np.diag([n for n in range(N)]).astype(complex)

def coherent_state(alpha: complex, N: int) -> np.ndarray:
    # |α> ∝ Σ α^n / √n! |n>  (normalize numerically)
    coeffs = [alpha**n / math.sqrt(math.factorial(n)) for n in range(N)]
    v = np.array(coeffs, dtype=complex).reshape((-1,1))
    v /= np.linalg.norm(v)
    return v

# -------------------------
# Channels (Kraus libraries)
# -------------------------

def kraus_depolarize_qubit(p: float, n_qubits: int) -> List[np.ndarray]:
    """Qubit depolarizing on first qubit (tensor I on remaining)."""
    if p < 0 or p > 1: raise ValueError("p in [0,1]")
    K0_1 = math.sqrt(1 - 3*p/4) * I2
    K1_1 = math.sqrt(p/4) * X
    K2_1 = math.sqrt(p/4) * Y
    K3_1 = math.sqrt(p/4) * Z
    if n_qubits == 1:
        return [K0_1, K1_1, K2_1, K3_1]
    tail = [I2]*(n_qubits-1)
    return [kron(K0_1,*tail), kron(K1_1,*tail), kron(K2_1,*tail), kron(K3_1,*tail)]

def kraus_amplitude_damp_qubit(gamma: float, n_qubits: int) -> List[np.ndarray]:
    if gamma < 0 or gamma > 1: raise ValueError("gamma in [0,1]")
    K0_1 = np.array([[1,0],[0, math.sqrt(1-gamma)]], dtype=complex)
    K1_1 = np.array([[0, math.sqrt(gamma)],[0, 0]], dtype=complex)
    if n_qubits == 1: return [K0_1, K1_1]
    tail = [I2]*(n_qubits-1)
    return [kron(K0_1,*tail), kron(K1_1,*tail)]

# -------------------------
# Operator & State wrappers
# -------------------------

@dataclass
class Operator:
    name: str
    mat: np.ndarray

    @property
    def dim(self) -> int:
        return dim_from_matrix(self.mat)

    def __mul__(self, other: "Operator") -> "Operator":
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch in operator product {self.name} * {other.name}")
        return Operator(f"({self.name}*{other.name})", self.mat @ other.mat)

    def __add__(self, other: "Operator") -> "Operator":
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch in operator sum {self.name} + {other.name}")
        return Operator(f"({self.name}+{other.name})", self.mat + other.mat)

    def tensor(self, other: "Operator") -> "Operator":
        return Operator(f"({self.name}⊗{other.name})", kron(self.mat, other.mat))

    def scale(self, c: complex) -> "Operator":
        return Operator(f"{c}*{self.name}", c * self.mat)

@dataclass
class Channel:
    name: str
    kind: str  # "unitary" | "kraus" | "affine"
    data: Union[np.ndarray, List[np.ndarray], Tuple[str, Tuple[float,int]]]

@dataclass
class QState:
    name: str
    rho: np.ndarray  # density matrix

    @property
    def dim(self) -> int:
        return self.rho.shape[0]

# -------------------------
# Normal-ordering term
# -------------------------

@dataclass
class AATerm:
    coeff: complex
    seq: List[str]  # list of 'a' or 'adag'

# -------------------------
# QSM Engine
# -------------------------

class QSM:
    def __init__(self):
        self.operators: Dict[str, Operator] = {}
        self.states: Dict[str, QState] = {}
        self.channels: Dict[str, Channel] = {}

        # algebra registry: name -> {gens:[], rels_raw:[], rules:[(regex, rhs_expr)]}
        self.algebras: Dict[str, Dict] = {}
        self.rewrite_rules: List[Tuple[re.Pattern, str]] = []

        # defaults
        self.default_qudit_dim: int = 2
        self.default_osc_N: int = 20
        self.rng = np.random.default_rng()

        # Built-in qubit ops
        for k, M in (("I",I2),("X",X),("Y",Y),("Z",Z),("H",H),("S",S),("T",T),("CNOT",CNOT)):
            self.operators[k] = Operator(k, M)

    # ---- State primitives ----

    def _pure_ket_qubitlike(self, bs: str) -> np.ndarray:
        if bs == "|0>": return np.array([[1],[0]], dtype=complex)
        if bs == "|1>": return np.array([[0],[1]], dtype=complex)
        if bs == "|+>": return (1/np.sqrt(2))*np.array([[1],[1]], dtype=complex)
        if bs == "|->": return (1/np.sqrt(2))*np.array([[1],[-1]], dtype=complex)
        raise ValueError(f"Unknown basis state {bs} for qubit-like init")

    def _pure_ket_qudit(self, k: int, d: int) -> np.ndarray:
        if not (0 <= k < d):
            raise ValueError(f"|{k}> out of range for d={d}")
        v = np.zeros((d,1), dtype=complex)
        v[k,0] = 1.0
        return v

    def new_state(self, name: str, basis: Optional[str]=None, rho: Optional[np.ndarray]=None,
                  d_qudit: Optional[int]=None):
        if rho is None:
            if basis is None:
                raise ValueError("Must provide basis or rho.")
            if re.fullmatch(r"\|([0-9]+)\>", basis):
                k = int(basis[1:-1])
                d = d_qudit if d_qudit is not None else self.default_qudit_dim
                ket = self._pure_ket_qudit(k, d)
            else:
                ket = self._pure_ket_qubitlike(basis)
            rho = ket @ ket.conj().T
        self.states[name] = QState(name, normalize_density(rho))

    def tensor_states(self, out_name: str, a_name: str, b_name: str):
        a = self.states[a_name].rho
        b = self.states[b_name].rho
        rho = kron(a, b)
        self.states[out_name] = QState(out_name, normalize_density(rho))

    # ---- Operator primitives ----

    def define_operator(self, name: str, mat: np.ndarray):
        self.operators[name] = Operator(name, mat)

    def get_op(self, token: str) -> Operator:
        # If it's already defined, return it
        if token in self.operators:
            return self.operators[token]

        # Bare tokens using defaults
        if token == "Xd":
            d = self.default_qudit_dim
            op = Operator(f"Xd({d})", Xd(d)); self.operators[token] = op; return op
        if token == "Zd":
            d = self.default_qudit_dim
            op = Operator(f"Zd({d})", Zd(d)); self.operators[token] = op; return op
        if token == "Id":
            d = self.default_qudit_dim
            op = Operator(f"Id({d})", Id(d)); self.operators[token] = op; return op
        if token == "a":
            N = self.default_osc_N
            op = Operator(f"a({N})", ladder_a(N)); self.operators[token] = op; return op
        if token == "adag":
            N = self.default_osc_N
            op = Operator(f"adag({N})", ladder_adag(N)); self.operators[token] = op; return op
        if token == "Nop":
            N = self.default_osc_N
            op = Operator(f"Nop({N})", number_op(N)); self.operators[token] = op; return op

        # Parametric rotations
        m = re.match(r"(R[XYZ])\(([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)\)", token)
        if m:
            kind = m.group(1)
            theta = float(m.group(2))
            M = RX(theta) if kind == "RX" else (RY(theta) if kind == "RY" else RZ(theta))
            op = Operator(token, M); self.operators[token] = op; return op

        # Parametric qudit/oscillator with explicit args
        m = re.match(r"X[dD]\(\s*([0-9]+)\s*\)", token)
        if m:
            d = int(m.group(1)); op = Operator(token, Xd(d)); self.operators[token]=op; return op
        m = re.match(r"Z[dD]\(\s*([0-9]+)\s*\)", token)
        if m:
            d = int(m.group(1)); op = Operator(token, Zd(d)); self.operators[token]=op; return op
        m = re.match(r"I[dD]\(\s*([0-9]+)\s*\)", token)
        if m:
            d = int(m.group(1)); op = Operator(token, Id(d)); self.operators[token]=op; return op
        m = re.match(r"a\(\s*([0-9]+)\s*\)", token)
        if m:
            N = int(m.group(1)); op = Operator(token, ladder_a(N)); self.operators[token]=op; return op
        m = re.match(r"adag\(\s*([0-9]+)\s*\)", token)
        if m:
            N = int(m.group(1)); op = Operator(token, ladder_adag(N)); self.operators[token]=op; return op
        m = re.match(r"Nop\(\s*([0-9]+)\s*\)", token)
        if m:
            N = int(m.group(1)); op = Operator(token, number_op(N)); self.operators[token]=op; return op

        raise KeyError(f"Unknown operator '{token}'")

    # ---- Channels ----

    def define_unitary_channel(self, name: str, Uop: Operator):
        if not is_unitary(Uop.mat):
            raise ValueError(f"Operator '{Uop.name}' is not unitary.")
        self.channels[name] = Channel(name, "unitary", Uop.mat)

    def define_kraus_channel(self, name: str, Ks: List[Operator]):
        mats = [K.mat for K in Ks]
        S = sum((dagger(K) @ K for K in mats), start=np.zeros_like(mats[0]))
        if not np.allclose(S, np.eye(S.shape[0]), atol=1e-6):
            raise ValueError("Kraus set is not trace-preserving: sum_i Ki†Ki != I")
        self.channels[name] = Channel(name, "kraus", mats)

    def define_builtin_channel(self, name: str, kind: str, p: float, n_qubits: int):
        if kind == "depolarize":
            Ks = kraus_depolarize_qubit(p, n_qubits)
        elif kind == "amplitude_damp":
            Ks = kraus_amplitude_damp_qubit(p, n_qubits)
        else:
            raise ValueError(f"Unknown builtin channel kind '{kind}'")
        self.channels[name] = Channel(name, "kraus", Ks)

    def define_affine_channel_depolarizeD(self, name: str, p: float, D: int):
        if p < 0 or p > 1:
            raise ValueError("p in [0,1] for depolarizeD")
        self.channels[name] = Channel(name, "affine", ("depolarizeD", (p, D)))

    def apply_channel(self, state_name: str, chan_name: str, out_name: Optional[str]=None):
        st = self.states[state_name]
        ch = self.channels[chan_name]
        rho = st.rho
        if ch.kind == "unitary":
            U = ch.data
            if U.shape != rho.shape:
                raise ValueError("Unitary dimension does not match state.")
            rho2 = U @ rho @ dagger(U)
        elif ch.kind == "kraus":
            Ks = ch.data
            if Ks[0].shape != rho.shape:
                raise ValueError("Kraus operators dimension does not match state.")
            rho2 = np.zeros_like(rho, dtype=complex)
            for K in Ks:
                rho2 += K @ rho @ dagger(K)
        elif ch.kind == "affine":
            tag, params = ch.data
            if tag == "depolarizeD":
                p, D = params
                if rho.shape != (D, D):
                    raise ValueError(f"depolarizeD: channel D={D} but state has dim {rho.shape[0]}")
                I = np.eye(D, dtype=complex)
                rho2 = (1.0 - p) * rho + (p / D) * I
            else:
                raise ValueError(f"Unknown affine channel '{tag}'")
        else:
            raise ValueError(f"Unknown channel kind '{ch.kind}'")
        oname = out_name or state_name
        self.states[oname] = QState(oname, normalize_density(rho2))
        return oname

    # ---- Measurement & Expectation ----

    def measure(self, state_name: str, Aop: Operator, out_name: Optional[str]=None) -> Tuple[float, float]:
        st = self.states[state_name]
        A = Aop.mat
        if not is_hermitian(A):
            raise ValueError("Measurement operator must be Hermitian.")
        w, _ = np.linalg.eigh(A)
        probs = []
        projectors = []
        for lam in w:
            P = projector_from_eigen(A, lam)
            p = (np.trace(P @ st.rho)).real
            probs.append(max(0.0, min(1.0, p)))
            projectors.append(P)
        Zp = sum(probs)
        if Zp <= 0:
            raise ValueError("All measurement probabilities are zero.")
        probs = [p/Zp for p in probs]
        idx = self.rng.choice(len(w), p=probs)
        lam = float(w[idx])
        P = projectors[idx]
        rho_post = P @ st.rho @ P
        rho_post = normalize_density(rho_post) if np.trace(rho_post).real > 1e-15 else st.rho
        oname = out_name or state_name
        self.states[oname] = QState(oname, rho_post)
        return lam, probs[idx]

    def expect(self, state_name: str, Aop: Operator) -> complex:
        st = self.states[state_name]
        return np.trace(st.rho @ Aop.mat)

    # -------------------------
    # Algebra declarations + Symbolic rewrite solver
    # -------------------------

    def declare_algebra(self, name: str, generators: List[str], relations_raw: List[str]):
        entry = {"gens": generators, "rels_raw": relations_raw, "rules": []}
        expanded: List[Tuple[str, str]] = []
        for r in relations_raw:
            r = r.strip()
            if not r: continue
            if r.upper() == "CCR":
                # canonical commutation [a,adag]=I  ->  a*adag = adag*a + I
                expanded.append(("a*adag", "adag*a + I"))
                continue
            m = re.match(r"comm\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*=\s*(.+)$", r)
            if m:
                A, B, RHS = m.group(1), m.group(2), m.group(3).strip()
                expanded.append((f"{A}*{B}", f"{B}*{A} + {RHS}"))
                continue
            if "=" not in r:
                raise ValueError(f"Relation must contain '=': {r}")
            lhs, rhs = r.split("=", 1)
            expanded.append((lhs.strip(), rhs.strip()))

        rules: List[Tuple[re.Pattern, str]] = []
        for lhs, rhs in expanded:
            lhs_tokens = [t.strip() for t in lhs.split("*") if t.strip()]
            pattern = r"\b" + r"\s*\*\s*".join(re.escape(tok) for tok in lhs_tokens) + r"\b"
            rules.append((re.compile(pattern), rhs))
        entry["rules"] = rules
        self.algebras[name] = entry
        self.rewrite_rules.extend(rules)

    def _reduce_expr_by_relations(self, expr: str, max_iter: int=50) -> str:
        prev = None
        out = expr
        it = 0
        while out != prev and it < max_iter:
            prev = out
            for (pat, rhs) in self.rewrite_rules:
                out = pat.sub(rhs, out)
            it += 1
        return out

    # -------------------------
    # Normal ordering (oscillator)
    # -------------------------

    @dataclass
    class _AATerm:
        coeff: complex
        seq: List[str]

    def _parse_a_adag_expr_to_terms(self, expr: str) -> Tuple[List["_AATerm"], int]:
        expr = expr.strip().replace(" ", "")
        Ns: List[int] = []

        def parse_factor(s: str, i: int):
            if s[i] == '(':
                terms, j = parse_sum(s, i+1)
                if j >= len(s) or s[j] != ')': raise ValueError("Mismatched parentheses")
                return terms, j+1
            if s.startswith("I", i):
                return [QSM._AATerm(1.0+0j, [])], i+1
            m = re.match(r"a\((\d+)\)", s[i:])
            if m:
                N = int(m.group(1)); Ns.append(N)
                return [QSM._AATerm(1.0+0j, ["a"])], i + m.end()
            m = re.match(r"adag\((\d+)\)", s[i:])
            if m:
                N = int(m.group(1)); Ns.append(N)
                return [QSM._AATerm(1.0+0j, ["adag"])], i + m.end()
            m = re.match(r"([+\-]?(\d+(\.\d*)?|\.\d+)([eE][+\-]?\d+)?)j", s[i:])
            if m:
                val = float(m.group(1))*1j; return [QSM._AATerm(val, [])], i + m.end()
            m = re.match(r"([+\-]?(\d+(\.\d*)?|\.\d+)([eE][+\-]?\d+)?)", s[i:])
            if m:
                val = float(m.group(1)); return [QSM._AATerm(val+0j, [])], i + m.end()
            raise ValueError(f"Unexpected token at '{s[i:i+10]}'")

        def mul_terms(A: List["QSM._AATerm"], B: List["QSM._AATerm"]) -> List["QSM._AATerm"]:
            out: List[QSM._AATerm] = []
            for a in A:
                for b in B:
                    out.append(QSM._AATerm(a.coeff*b.coeff, a.seq + b.seq))
            return out

        def parse_product(s: str, i: int):
            terms, i = parse_factor(s, i)
            while i < len(s) and s[i] == '*':
                rhs, i = parse_factor(s, i+1)
                terms = mul_terms(terms, rhs)
            return terms, i

        def add_terms(A: List["QSM._AATerm"], B: List["QSM._AATerm"], sign: int=+1) -> List["QSM._AATerm"]:
            out: List[QSM._AATerm] = A.copy()
            for b in B:
                out.append(QSM._AATerm(sign*b.coeff, b.seq))
            return out

        def parse_sum(s: str, i: int):
            terms, i = parse_product(s, i)
            while i < len(s) and s[i] in "+-":
                op = s[i]; rhs, i = parse_product(s, i+1)
                terms = add_terms(terms, rhs, +1 if op == '+' else -1)
            return terms, i

        terms, idx = parse_sum(expr, 0)
        if idx != len(expr):
            raise ValueError("Could not fully parse normal_order expression.")

        merged: Dict[Tuple[str,...], complex] = {}
        for t in terms:
            key = tuple(t.seq)
            merged[key] = merged.get(key, 0+0j) + t.coeff
        terms2 = [QSM._AATerm(c, list(k)) for k,c in merged.items() if abs(c) > 1e-15]

        Nuniq = list(set(Ns)) or [self.default_osc_N]
        if len(Nuniq) != 1:
            raise ValueError(f"normal_order: inconsistent oscillator truncations N={Nuniq}")
        return terms2, Nuniq[0]

    def _normal_order_term(self, term: "_AATerm") -> List["_AATerm"]:
        seq = term.seq
        for i in range(len(seq)-1):
            if seq[i] == "a" and seq[i+1] == "adag":
                # a*adag = adag*a + I
                seq_swapped = seq.copy()
                seq_swapped[i], seq_swapped[i+1] = seq_swapped[i+1], seq_swapped[i]
                t1 = QSM._AATerm(term.coeff, seq_swapped)
                t2 = QSM._AATerm(term.coeff, seq[:i] + seq[i+2:])  # I
                r1 = self._normal_order_term(t1)
                r2 = self._normal_order_term(t2)
                return r1 + r2
        return [term]

    def _normal_order_terms(self, terms: List["_AATerm"]) -> List["_AATerm"]:
        out: List[QSM._AATerm] = []
        for term in terms:
            out.extend(self._normal_order_term(term))
        merged: Dict[Tuple[str,...], complex] = {}
        for t in out:
            key = tuple(t.seq)
            merged[key] = merged.get(key, 0+0j) + t.coeff
        return [QSM._AATerm(c, list(k)) for k,c in merged.items() if abs(c) > 1e-15]

    def normal_order_operator(self, expr: str, N: Optional[int]=None) -> Operator:
        terms, Ndet = self._parse_a_adag_expr_to_terms(expr)
        Nuse = N if N is not None else Ndet
        ordered = self._normal_order_terms(terms)
        a = ladder_a(Nuse); adag = ladder_adag(Nuse)
        def seq_to_mat(seq: List[str]) -> np.ndarray:
            M = np.eye(Nuse, dtype=complex)
            for s in seq:
                if s == "a": M = a @ M
                elif s == "adag": M = adag @ M
                else: raise ValueError("Unexpected symbol in sequence")
            return M
        Mtot = np.zeros((Nuse, Nuse), dtype=complex)
        for t in ordered:
            Mtot += t.coeff * seq_to_mat(t.seq)
        return Operator(f"normal_order({expr})", Mtot)

    # -------------------------
    # Parser / Interpreter
    # -------------------------

    _re_comment = re.compile(r"//.*$")
    _re_float = re.compile(r"[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?")
    _re_ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

    def _tokenize_op_expr(self, expr: str) -> List[str]:
        expr = expr.strip().replace("otimes", "⊗")
        for sym in ["(", ")", "+", "-", "*", "⊗", "/", ","]:
            expr = expr.replace(sym, f" {sym} ")
        return [t for t in expr.split() if t]

    def _eval_op_expr(self, expr_str: str) -> Operator:
        # Apply symbolic relation rules (e.g., CCR)
        expr_str = self._reduce_expr_by_relations(expr_str)
        tokens = self._tokenize_op_expr(expr_str)

        def to_value(tok: str) -> Union[Operator, float, complex]:
            if tok in ("i","j"): return 1j
            if tok == "sqrt2": return math.sqrt(2.0)
            if tok == "I": return 1.0  # scalar identity
            if self._re_ident.fullmatch(tok):
                return self.get_op(tok)  # identifiers (including bare Xd, a, etc.)
            if self._re_float.fullmatch(tok): return float(tok)
            if tok == ",": return tok
            raise ValueError(f"Unknown token in operator expr: {tok}")

        def apply_bin(opstack: List[str], valstack: List[Union[Operator,float,complex]]):
            op = opstack.pop()
            b = valstack.pop()
            a = valstack.pop()
            def promote_scalar(x, dim) -> Operator:
                return Operator("scalarI", complex(x) * np.eye(dim, dtype=complex))
            if op in ("*", "⊗", "+", "-"):
                if op == "⊗":
                    if isinstance(a, (float,complex)) or isinstance(b, (float,complex)):
                        raise ValueError("Tensor product requires operators, not bare scalars.")
                    valstack.append(a.tensor(b))
                elif op == "*":
                    if isinstance(a, (float,complex)) and isinstance(b, Operator):
                        valstack.append(b.scale(a))
                    elif isinstance(a, Operator) and isinstance(b, (float,complex)):
                        valstack.append(a.scale(b))
                    elif isinstance(a, Operator) and isinstance(b, Operator):
                        valstack.append(a * b)
                    else:
                        valstack.append(a*b)
                elif op == "+":
                    if isinstance(a, Operator) and isinstance(b, Operator):
                        if a.dim != b.dim:
                            raise ValueError("Operator dimension mismatch in '+'")
                        valstack.append(a + b)
                    elif isinstance(a, Operator) and isinstance(b, (float,complex)):
                        valstack.append(a + promote_scalar(b, a.dim))
                    elif isinstance(a, (float,complex)) and isinstance(b, Operator):
                        valstack.append(promote_scalar(a, b.dim) + b)
                    else:
                        valstack.append(a + b)
                elif op == "-":
                    if isinstance(a, Operator) and isinstance(b, Operator):
                        if a.dim != b.dim:
                            raise ValueError("Operator dimension mismatch in '-'")
                        valstack.append(a + b.scale(-1))
                    elif isinstance(a, Operator) and isinstance(b, (float,complex)):
                        valstack.append(a + promote_scalar(-b, a.dim))
                    elif isinstance(a, (float,complex)) and isinstance(b, Operator):
                        valstack.append(promote_scalar(a, b.dim) + b.scale(-1))
                    else:
                        valstack.append(a - b)
            else:
                raise ValueError(f"Unknown operator {op}")

        prec = {"⊗":3, "*":3, "+":2, "-":2}
        valstack: List[Union[Operator,float,complex]] = []
        opstack: List[str] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]

            # Parse function calls like Xd(5), RX(1.2), a(30)
            if self._re_ident.fullmatch(t) and i+1 < len(tokens) and tokens[i+1] == "(":
                depth = 0
                j = i + 1
                inner_tokens: List[str] = []
                while j < len(tokens):
                    if tokens[j] == "(":
                        depth += 1
                        if depth > 1:
                            inner_tokens.append(tokens[j])
                    elif tokens[j] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                        inner_tokens.append(tokens[j])
                    else:
                        inner_tokens.append(tokens[j])
                    j += 1
                if j >= len(tokens) or tokens[j] != ")":
                    raise ValueError("Unmatched '(' in operator expression.")
                inner_str = "".join(inner_tokens).replace(" ", "")
                func_token = f"{t}({inner_str})"
                valstack.append(self.get_op(func_token))
                i = j + 1
                continue

            if t == "(":
                opstack.append(t)
            elif t == ")":
                while opstack and opstack[-1] != "(":
                    apply_bin(opstack, valstack)
                if not opstack:
                    raise ValueError("Mismatched parentheses.")
                opstack.pop()
            elif t in prec:
                while opstack and opstack[-1] in prec and prec[opstack[-1]] >= prec[t]:
                    apply_bin(opstack, valstack)
                opstack.append(t)
            else:
                valstack.append(to_value(t))
            i += 1

        while opstack:
            if opstack[-1] == "(":
                raise ValueError("Mismatched parentheses.")
            apply_bin(opstack, valstack)

        if len(valstack) != 1:
            raise ValueError("Invalid operator expression.")
        v = valstack[0]
        if isinstance(v, Operator):
            return v
        return Operator("scalarI", complex(v)*np.eye(2, dtype=complex))

    def parse_line(self, line: str):
        # strip comments/whitespace (robust to weird Android whitespace)
        line = self._re_comment.sub("", line)
        line = "".join(ch if ch != "\u00A0" else " " for ch in line)  # NBSP -> space
        line = line.strip()
        if not line: return

        # qudit d
        m = re.match(r"qudit\s+([0-9]+)\s*$", line)
        if m:
            self.default_qudit_dim = int(m.group(1)); return

        # oscillator N
        m = re.match(r"oscillator\s+([0-9]+)\s*$", line)
        if m:
            self.default_osc_N = int(m.group(1)); return

        # seed s
        m = re.match(r"seed\s+([0-9]+)\s*$", line)
        if m:
            self.rng = np.random.default_rng(int(m.group(1)))
            random.seed(int(m.group(1))); return

        # algebra NAME = {GenList | RelList}
        m = re.match(r"algebra\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{(.+)\}", line)
        if m:
            name = m.group(1); body = m.group(2)
            if "|" in body:
                genpart, relpart = body.split("|", 1)
            else:
                genpart, relpart = body, ""
            gens = [g.strip() for g in genpart.split(",") if g.strip()]
            rels = [r.strip() for r in relpart.split(",") if r.strip()]
            self.declare_algebra(name, gens, rels); return

        # state NAME = init(|0> etc.)
        m = re.match(r"state\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*init\(\s*(\|(?:0|1|\+|\-)\>)\s*\)\s*$", line)
        if m:
            name, bs = m.group(1), m.group(2); self.new_state(name, basis=bs); return

        # state NAME = initd(|k>, d)
        m = re.match(r"state\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*initd\(\s*(\|[0-9]+\>)\s*,\s*([0-9]+)\s*\)\s*$", line)
        if m:
            name, bsk, d = m.group(1), m.group(2), int(m.group(3))
            self.new_state(name, basis=bsk, d_qudit=d); return

        # state NAME = coherent(alpha, N)
        m = re.match(r"state\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*coherent\(\s*([^\s,]+)\s*,\s*([0-9]+)\s*\)\s*$", line)
        if m:
            name = m.group(1); alpha_s = m.group(2); N = int(m.group(3))
            try: alpha = complex(alpha_s.replace("i","j"))
            except Exception: alpha = float(alpha_s)
            v = coherent_state(alpha, N); rho = v @ v.conj().T
            self.new_state(name, rho=rho); return

        # state dst = src
        m = re.match(r"state\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", line)
        if m:
            dst, src = m.group(1), m.group(2)
            if src not in self.states: raise KeyError(f"Unknown state '{src}'")
            self.states[dst] = QState(dst, self.states[src].rho.copy()); return

        # tensor dst = tensor(a,b)
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*tensor\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*$", line)
        if m:
            dst, a, b = m.group(1), m.group(2), m.group(3)
            self.tensor_states(dst, a, b); return

        # operator NAME = normal_order(EXPR [, N])
        m = re.match(r"operator\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*normal_order\(\s*(.+)\s*\)\s*$", line)
        if m:
            name, inside = m.group(1), m.group(2)
            parts = [p.strip() for p in inside.split(",")]
            if len(parts) == 2: expr, N = parts[0], int(parts[1])
            else: expr, N = parts[0], None
            op = self.normal_order_operator(expr, N=N)
            self.define_operator(name, op.mat); return

        # operator NAME = Expr
        m = re.match(r"operator\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
        if m:
            name, expr = m.group(1), m.group(2)
            op = self._eval_op_expr(expr)
            self.define_operator(name, op.mat); return

        # ---- channels ----

        # chan NAME = unitary(OP_OR_EXPR)
        m = re.match(r"(?:chan|channel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*unitary\(\s*(.+)\s*\)\s*$", line)
        if m:
            name = m.group(1)
            op_expr = m.group(2).strip()
            # Allow just a name or full expression inside unitary(...)
            U = self._eval_op_expr(op_expr)
            self.define_unitary_channel(name, U); return

        # chan NAME = kraus({K1, K2, ...})  where Ki can be names or expressions
        m = re.match(r"(?:chan|channel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*kraus\(\s*\{\s*(.+)\s*\}\s*\)\s*$", line)
        if m:
            name = m.group(1)
            inner = m.group(2)
            items = [x.strip() for x in inner.split(",") if x.strip()]
            Ks = [self._eval_op_expr(x) for x in items]
            self.define_kraus_channel(name, Ks); return

        # built-in qubit channels
        m = re.match(r"(?:chan|channel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(depolarize|amplitude_damp)\(\s*([0-9eE\.\+\-]+)\s*,\s*([0-9]+)\s*\)\s*$", line)
        if m:
            name = m.group(1); kind = m.group(2); p = float(m.group(3)); nq = int(m.group(4))
            self.define_builtin_channel(name, kind, p, nq); return

        # depolarizeD(p, D)
        m = re.match(r"(?:chan|channel)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*depolarizeD\(\s*([0-9eE\.\+\-]+)\s*,\s*([0-9]+)\s*\)\s*$", line)
        if m:
            name = m.group(1); p = float(m.group(2)); D = int(m.group(3))
            self.define_affine_channel_depolarizeD(name, p, D); return

        # apply: dst = apply(state, channel)
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*apply\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*$", line)
        if m:
            dst, sname, cname = m.group(1), m.group(2), m.group(3)
            self.apply_channel(sname, cname, out_name=dst); return

        # expect: v = expect(state, OperatorExpr)
        m = re.match(r"expect\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*expect\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+)\)\s*$", line)
        if m:
            vname, sname, oexpr = m.group(1), m.group(2), m.group(3)
            op = self._eval_op_expr(oexpr)
            val = self.expect(sname, op)
            self.operators[vname] = Operator(vname, np.array([[val+0j]], dtype=complex))
            print(f"[EXPECT] {vname} := {val}"); return

        # measure: r = measure(state, OperatorExpr)
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*measure\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(.+)\)\s*$", line)
        if m:
            rname, sname, oexpr = m.group(1), m.group(2), m.group(3)
            op = self._eval_op_expr(oexpr)
            lam, prob = self.measure(sname, op)
            self.operators[rname] = Operator(rname, np.array([[lam+0j]], dtype=complex))
            print(f"[MEAS] {rname} := eigenvalue {lam:.6g} with p={prob:.6g}"); return

        # error_correct: s = error_correct(state, [[5,1,3]])
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*error_correct\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\[\[\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*\]\]\s*\)\s*$", line)
        if m:
            dst, sname, n,k,d = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
            if (n,k,d) != (5,1,3):
                raise NotImplementedError("Only [[5,1,3]] demo recovery is implemented in this prototype.")
            rho = self._recover_513(self.states[sname].rho)
            self.states[dst] = QState(dst, normalize_density(rho)); return

        raise ValueError(f"Cannot parse line: {line}")

    # -------------------------
    # Five-qubit [[5,1,3]] stabilizer recovery (demo)
    # -------------------------

    def _pauli_on_n(self, which: str, pos: int, n: int) -> np.ndarray:
        P = {"I":I2, "X":X, "Y":Y, "Z":Z}[which]
        ops = []
        for i in range(n):
            ops.append(P if i==pos else I2)
        return kron(*ops)

    def _stabilizers_513(self) -> List[np.ndarray]:
        S1 = kron(X, Z, Z, X, I2)
        S2 = kron(I2, X, Z, Z, X)
        S3 = kron(X, I2, X, Z, Z)
        S4 = kron(Z, X, I2, X, Z)
        return [S1,S2,S3,S4]

    def _syndrome_513(self, rho: np.ndarray) -> Tuple[int,int,int,int]:
        syn = []
        for S in self._stabilizers_513():
            Pp = projector_from_eigen(S, +1.0)
            Pm = projector_from_eigen(S, -1.0)
            p_plus = (np.trace(Pp @ rho)).real
            p_minus = (np.trace(Pm @ rho)).real
            bit = 0 if p_plus >= p_minus else 1
            syn.append(bit)
        return tuple(syn)

    def _recover_513(self, rho: np.ndarray) -> np.ndarray:
        n = int(round(math.log2(rho.shape[0])))
        if n != 5:
            raise ValueError("[[5,1,3]] recovery expects a 5-qubit state.")
        syn_map: Dict[Tuple[int,int,int,int], np.ndarray] = {}
        Id5 = np.eye(rho.shape[0], dtype=complex)
        for pos in range(5):
            for Pname in ("X","Y","Z"):
                E = self._pauli_on_n(Pname, pos, 5)
                rho_err = E @ rho @ dagger(E)
                s = self._syndrome_513(rho_err)
                syn_map[s] = E
        s_meas = self._syndrome_513(rho)
        Ecor = syn_map.get(s_meas, Id5)
        return Ecor @ rho @ dagger(Ecor)

    # -------------------------
    # CLI / REPL
    # -------------------------

    def run_file(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if line.strip() == "" or line.strip().startswith("//"):
                    continue
                try:
                    self.parse_line(line)
                except Exception as e:
                    raise RuntimeError(f"[{path}:{ln}] {e}") from e

    def repl(self):
        print("QSM REPL. Type 'quit' to exit.")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if line.lower() in ("quit","exit"):
                break
            if not line:
                continue
            try:
                self.parse_line(line)
            except Exception as e:
                print(f"ERR: {e}")

# -------------------------
# Examples / main
# -------------------------

def demo_bell():
    qsm = QSM()
    qsm.new_state("psi", "|0>")
    qsm.new_state("phi", "|0>")
    qsm.tensor_states("psi2", "psi", "phi")
    H1 = kron(H, I2)
    qsm.define_operator("H1", H1)
    qsm.define_unitary_channel("UH", qsm.get_op("H1"))
    qsm.apply_channel("psi2", "UH")
    qsm.define_unitary_channel("UCN", qsm.get_op("CNOT"))
    qsm.apply_channel("psi2", "UCN")
    opZZ = Operator("ZZ", kron(Z, Z))
    lam, p = qsm.measure("psi2", opZZ)
    print(f"Bell ZZ outcome: {lam} (p={p:.4f})")

def demo_513():
    qsm = QSM()
    qsm.new_state("q0", "|0>")
    qsm.new_state("q1", "|0>")
    qsm.new_state("q2", "|0>")
    qsm.new_state("q3", "|0>")
    qsm.new_state("q4", "|0>")
    qsm.tensor_states("q01", "q0", "q1")
    qsm.tensor_states("q012", "q01", "q2")
    qsm.tensor_states("q0123", "q012", "q3")
    qsm.tensor_states("q", "q0123", "q4")
    E = kron(I2, I2, X, I2, I2)
    q = qsm.states["q"].rho
    q_err = E @ q @ dagger(E)
    qsm.states["q"] = QState("q", q_err)
    rho_rec = qsm._recover_513(qsm.states["q"].rho)
    print("Recovery trace distance (||ρ-ρ_rec||_1) ~", np.linalg.norm(q - rho_rec, ord=1))

if __name__ == "__main__":
    if len(sys.argv) == 1:
        QSM().repl()
    elif len(sys.argv) == 2:
        arg = sys.argv[1]
        if arg == "--demo-bell":
            demo_bell()
        elif arg == "--demo-513":
            demo_513()
        else:
            QSM().run_file(arg)
    else:
        print("Usage: python qsm.py [<script.qsml> | --demo-bell | --demo-513]")
