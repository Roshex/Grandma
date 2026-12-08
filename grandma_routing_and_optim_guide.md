# GRANDMA v2.8.0 — Reconciliation Routing, `--optim` Bitmask Matrix & Engine Performance Guide

## 1. End-to-End Routing Flowchart

### Rationale:
- **Pairwise**: a modern implementation of GRAMPA's reconciliation algorithm.
- **Sweep**: much faster on low/mid -c, but cannot run on multi-target MTs or high -c.
- **DP**: faster only on multi-target MTs and requires no cap -c.
- **Gray code:** enumeration that makes Sweep and Pairwise faster, but is mutually exclusive with DP.
- **Multi-target Sweep DP:** combines the advantages of Sweep and DP; runs in all regimes, requires no cap, fastest everywhere.

```mermaid
flowchart TD
    A["CLI Entry: --engine OR --optim (0..31)"] --> B{"--optim given?"}
    B -- Yes --> C["engine = 'custom'\nauto_route = False\nuse_cap = True (default 15)"]
    B -- No --> D["ENGINES preset lookup\n(config.py:313-321)"]

    D --> D1["grampa: optim=3 (1|2)\ncap=15, auto=F\n(const, all tied maps)"]
    D --> D2["pw: optim=11 (1|2|8)\ncap=15, auto=F\n(exact, all tied maps)"]
    D --> D3["sw-pw: optim=15 (1|2|4|8)\ncap=15, auto=F\n(exact, all tied maps)"]
    D --> D4["dp: optim=27 (1|2|8|16)\ncap=NO_CAP, auto=F\n(exact, canonical alpha*)"]
    D --> D5["sw-dp: optim=31 (1|2|4|8|16)\ncap=15, auto=F\n(exact, canonical alpha*)"]
    D --> D6["routed: optim=31 (1|2|4|8|16)\ncap=NO_CAP, auto=T\n(exact, canonical alpha*)"]
    D --> D7["mswdp [DEFAULT]: optim=29 (1|4|8|16)\ncap=NO_CAP, auto=F\n(exact, canonical alpha*)"]

    C --> E{"reconciler_uses_sweep?\nbit2(4) ON AND mode not in\n(st-only,check-nums,repair,build-mts)\nAND no pending MUL recovery"}
    D1 --> E
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    D6 --> E
    D7 --> E

    E -- "No -> run_recon()" --> P0["Build ALL candidate MUL-trees\ncull() & pickle groups\n(adaptive 1-pass vs 2-pass:\nf* = 1 - r_dedup / rho_map)"]
    E -- "Yes" --> H0{"mswdp OR routed AND\nn_best / M > 0.7?\n(main.py:187)"}
    H0 -- "Yes (high map demand)" --> P0
    H0 -- "No" --> E2{"engine == 'mswdp'?"}

    E2 -- "Yes -> run_mswdp()" --> M1["Unified Multi-Graft Target-Swept DP\n1. Forest block decomposition (Thm 4.6)\n   across ALL single (c=2) + multi (c>=3) MTs\n2. Hoisted vectorized DP over all targets\n   (no MT build, no group collapse, no cap)\n3. Materialize & DP-map ONLY top n_best"]
    M1 --> P1

    E2 -- "No -> run_sweep()" --> S1["1. Split candidates into:\n- single (1 target, c=2)\n- multi (nesting='model', c>=3)"]
    S1 --> S2["2. Filter single-target cap\n(bypassed if auto_route=T)"]
    S2 --> S3{"multi non-empty?"}
    S3 -- Yes --> S4["Eager pairwise set:\nBuild multi MTs + index 0\ncull() + recon_all()"]
    S3 -- No --> S5["Score index 0 directly\n(reconcile_sl, no pool)"]
    S4 --> S6
    S5 --> S6

    S6{"LEVEL 1 ROUTING\nauto_route == True?\n(-e routed only)"}
    S6 -- No --> S7["light = ALL kept GTs\nheavy = empty"]
    S6 -- Yes --> S8["route_by_sweep_work():\nCompare sweep_ms vs dp_ms\n(AUTO_COST) + check exact\nhigh-map-demand break-even"]
    S8 --> S9{"High map demand?\n(K/M > 1 - T_hyb / T_pw1)"}
    S9 -- Yes --> P0
    S9 -- No --> S10{"Savings on heavy GTs\n> BUILD_MT * n_single?"}
    S10 -- No --> S7
    S10 -- Yes --> S11["Split GTs:\nlight -> TargetSweep\nheavy -> Step 4b build + recon_all()"]

    S7 --> SW["TargetSweep.score_all_targets()\nClassical 1-graft sweep (c=2)\nUses: bit0(dedup), bit1(Gray), bit3(exact)\nThen materialize & map top n_best"]
    S11 --> SW
    S11 --> P1
    SW --> P1

    P0 --> P1["Pairwise Worker: _worker_recon_single()\nSymmetric Level-2 dispatch for retmap=F AND retmap=T"]
    S4 --> P1

    P1 --> L2{"LEVEL 2 ROUTING\n(identical for scoring & mapping)"}
    L2 --> L2A{"bit4 (use_dp) ON?"}
    L2A -- "No (grampa, pw, sw-pw)" --> ENUM_ALL["reconcile_permutation()\nGray (bit1) or Naive\nretmap=T: ALL tied maps"]
    L2A -- Yes --> L2B{"auto_route (-e routed ONLY)\nAND log2_combinations <= 5.0?"}
    L2B -- "Yes (small pair <= 32)" --> ENUM_CAN["reconcile_permutation() [Gray]\nretmap=T: reduce to\ncanonical alpha* + n_maps"]
    L2B -- "No (dp, sw-dp, mswdp, or > 32)" --> DP["retmap=F: reconcile_dp()\nretmap=T: reconcile_dp_map()\nPolynomial in units g\ncanonical alpha* + n_maps\n(fallback to enum ONLY if non-binary GT)"]
```

---

## 2. Clarifying Routing in `dp`, `sw-dp`, `routed`, and `mswdp`

| Engine | Uses `TargetSweep`? | Uses Multi-Graft TS-DP? | Multi-target ($c \ge 3$) path | Level-1 GT split (`route_by_sweep_work`)? | Level-2 `pw` routing (`AUTO_ENUM_WORK = 5.0`)? | High-map-demand 1-pass shortcut? |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **`dp`** | No | No | Pairwise DP (`reconcile_dp`) | No | **No** (`enum_work=None`) | Pairwise $f^* = 1 - r_{\text{dedup}} / 2.2$ |
| **`sw-dp`** | Yes ($c=2$) | No | **Eager pairwise DP** (`reconcile_dp`, not `pw`) | No | **No** (`enum_work=None`) | No |
| **`routed`** | Yes ($c=2$) | No | Eager pairwise DP (`reconcile_dp` / Gray $\le 32$) | **Yes** | **Yes** ($\le 2^5 = 32$ → Gray `pw`) | Pre-GT `0.7` + exact `AUTO_COST` break-even |
| **`mswdp`** | No | **Yes** (all $c \ge 2$) | **Unified TS-DP** (`run_mswdp`) | No (all GTs polynomial) | **No** (`enum_work=None` on winner maps) | Pre-GT `0.7` (`main.py:187`) |

Key implementation pointers:
- **Level-2 dispatch** ([`reconcile.py`](/grandma/reconcile.py#L254-L273), [`_recon_state`](/grandma/reconcile.py#L667-L668)): `enum_work = AUTO_ENUM_WORK if tcf.auto_route else None`. For `dp`, `sw-dp`, and `mswdp`, `enum_work` is `None`, so `_worker_recon_single` never routes to `reconcile_permutation`.
- **Defensive fallback inside DP** ([`reconcile_dp`](/grandma/core.py#L2967-L2970), [`reconcile_dp_map`](/grandma/core.py#L3340-L3342)): falls back to `reconcile_permutation` **only** if `_dp_setup` returns `None` (a non-binary gene tree node or non-clade unit). On valid binary gene trees, this never fires.
- **Bit 1 (`use_gray`, `+2`) on `dp` vs `sw-dp`:** in `sw-dp`, Gray code is used inside the classical 1-graft `TargetSweep` (which is why `sw-dp` still enforces `DEFAULT_CAP = 15`); in `dp`, bit 1 has no effect during normal binary-GT execution: `+1` and `+3` execute identical DP code.

---

## 3. Complete 5-Bit `--optim` Matrix (`0..31`) & All 7 `--engine` Presets

### The 5 Bits of `--optim`
| Bit | Value | Flag | Changes Scores? | Changes `detailed.txt` Maps? | Where It Acts |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **0** | `+1` | `dedup_gts` | No | No | Collapses isomorphic gene trees into weighted representatives (duplicate fraction $\ge 0.05$, with serial latch across depths). |
| **1** | `+2` | `use_gray` | No | No | Reflected mixed-radix Gray code (1 unit flips per step) in `PairwiseRecon` enumeration and classical 1-graft `TargetSweep`. Unused by `dp` and `mswdp`. |
| **2** | `+4` | `use_sweep` | No | No | Enables target-swept scoring (`run_mswdp` for `-e mswdp`, `run_sweep` for `sw-pw`/`sw-dp`/`routed`) without building all candidate MUL-trees. |
| **3** | `+8` | `use_exact` | **YES** | **YES** | Exact unit states (up to $2c-1$ per multi-leaf unit; Theorem 2.3). Off = legacy GRAMPA constant states. |
| **4** | `+16` | `use_dp` | No | **YES** (format: canonical $\alpha^*$ + tie count vs all tied maps) | Polynomial DP for **both** pairwise scoring (`reconcile_dp`) and winner mapping (`reconcile_dp_map`), and unified TS-DP in `mswdp`. |

### All 32 `--optim` Combinations Grouped by Execution Path
| `--optim` Range | Bit 4 (DP) | Bit 3 (Exact) | Bit 2 (Sweep) | Bits 0–1 (Dedup / Gray) | Single-Target Execution (`c = 2`) | Multi-Target Execution (`c >= 3`) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`0..3`** | Off | Const | Off | `0`: none, `1`: dedup, `2`: Gray, `3`: both | Build all MTs → pairwise enum (const; all tied maps) | Same |
| **`4..7`** | Off | Const | **On** | `4`: none, `5`: dedup, `6`: Gray, `7`: both | `TargetSweep` (const) + enum winner maps (all tied) | Single → `TargetSweep`; Multi → pairwise enum (const) |
| **`8..11`** | Off | **Exact** | Off | `8`: none, `9`: dedup, `10`: Gray, `11`: both | Build all MTs → pairwise enum (exact; all tied maps) | Same |
| **`12..15`** | Off | **Exact** | **On** | `12`: none, `13`: dedup, `14`: Gray, `15`: both | `TargetSweep` (exact) + enum winner maps (all tied) | Single → `TargetSweep`; Multi → pairwise enum (exact) |
| **`16..19`** | **On** | Const | Off | `16`: none, `17`: dedup, `18`: Gray\*, `19`: both\* | Build all MTs → **forced pairwise DP** (const; canonical $\alpha^*$) | Same |
| **`20..23`** | **On** | Const | **On** | `20`: none, `21`: dedup, `22`: Gray, `23`: both | `TargetSweep` (const) + **DP canonical winner maps** | Single → `TargetSweep`; Multi → **forced pairwise DP** (const) |
| **`24..27`** | **On** | **Exact** | Off | `24`: none, `25`: dedup, `26`: Gray\*, `27`: both\* | Build all MTs → **forced pairwise DP** (exact; canonical $\alpha^*$) | Same |
| **`28..31`** | **On** | **Exact** | **On** | `28`: none, `29`: dedup, `30`: Gray, `31`: both | `TargetSweep` (exact) + **DP canonical winner maps** | Single → `TargetSweep`; Multi → **forced pairwise DP** (exact) |

*\*In `16..19` and `24..27` (`use_dp=True, auto_route=False`), bit 1 (`use_gray`) has no effect on valid binary gene trees because DP handles both scoring and mapping unconditionally.*

### All 7 `--engine` Presets ([`config.py`](/grandma/config.py#L313-L321))
| `--engine` | Equivalent `--optim` | Default Cap | `auto_route` | Scoring Mode | Detailed Maps (`grandma-detailed.txt`) | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`grampa`** | `3` (`1\|2`) | `15` | `False` | Constant | Every tied map (all rows) | Exact byte-for-byte GRAMPA 1.4 reproduction (`scores.txt` & `detailed.txt`). |
| **`pw`** | `11` (`1\|2\|8`) | `15` | `False` | Exact | Every tied map (all rows) | Reference pairwise enumeration with exact unit states. |
| **`sw-pw`** | `15` (`1\|2\|4\|8`) | `15` | `False` | Exact | Every tied map (all rows) | Classical 1-graft sweep + pairwise enumeration when all tied maps are needed. |
| **`dp`** | `25` (`1\|8\|16`) | `NO_CAP` | `False` | Exact | Canonical $\alpha^*$ + tie count | Uncapped forced pairwise DP (also handles multi-labelled species trees & `-n -4` map-all runs). |
| **`sw-dp`** | `31` (`1\|2\|4\|8\|16`) | `15` | `False` | Exact | Canonical $\alpha^*$ + tie count | Capped classical 1-graft sweep ($c=2$) + eager pairwise DP ($c \ge 3$). |
| **`routed`** | `NA` (`1\|2\|4\|8\|16`) | `NO_CAP` | `True` | Exact | Canonical $\alpha^*$ + tie count | Uncapped 2-level adaptive router (Level-1 sweep/DP per GT + Level-2 Gray/DP per pair at $\le 32$). |
| **`mswdp`** *(default)* | `NA` (`1\|4\|8\|16`) | `NO_CAP` | `False` | Exact | Canonical $\alpha^*$ + tie count | **Production default:** unified polynomial Multi-Graft Target-Swept DP across all $c \ge 2$ candidates (1st or within 1% across all 6 regimes and 5× faster than `dp` across iterative depths). |
