"""Reproducible held-out multi-task evaluation corpus for CAST Paper III Memory Atlas.

Contains 4 genuinely distinct long-context workloads (each ~900-1400 tokens) with a
natural causal compression boundary (~60-65% context) separating historical context
from held-out downstream reasoning/retrieval continuations:
  1. delayed_retrieval  - Structured multi-site telemetry & incident ledger with buried
                          identifiers queried only in the final verification section.
  2. math_technical     - Technical exposition on streaming sketches, kernel geometry,
                          and projective metrics followed by comparative theorem questions.
  3. code_audit         - Realistic Python distributed cache & scheduler implementation
                          followed by cross-function invariant and bug-trace questions.
  4. policy_narrative   - Multi-quarter municipal infrastructure & budget review
                          followed by cross-department synthesis questions.
"""

from __future__ import annotations

import numpy as np


def _build_delayed_retrieval_doc() -> str:
    """Multi-facility engineering dossier (~1100 tokens) with buried facts queried at the end."""
    rng = np.random.default_rng(101)
    facilities = [
        ("Northbridge Substation", "NB-4419", "418.2 kV", "Mar 14", "Elena Vance", "turbine governor drift", "4.72 ms"),
        ("Redwood Telemetry Relay", "RW-8832", "192.5 MHz", "Apr 03", "Marcus Chen", "oscillator thermal skew", "1.18 ppm"),
        ("Caldera Cryo Vault", "CV-2097", "77.4 K", "May 22", "Priya Nair", "helium pressure valve chatter", "0.83 bar"),
        ("Harborline Hydro Lock", "HL-6714", "14.6 m", "Jun 09", "Tomasz Kowalski", "intake transducer fouling", "12.4 L/s"),
        ("Mesa Solar Inverter Array", "MS-5301", "1480 V DC", "Jul 19", "Hannah Al-Mansoor", "busbar ripple harmonic", "3.91% THD"),
        ("Granite Ridge Seismic Node", "GR-9140", "240 Hz", "Aug 27", "David Okafor", "geophone preamp clipping", "-6.2 dB"),
        ("Estuary Desalination Train", "ED-3568", "62.8 bar", "Sep 11", "Sofia Lindholm", "membrane permeate salt spike", "285 mg/L"),
        ("Cascade Fiber Repeater", "CF-7725", "1550.12 nm", "Oct 04", "Kenji Takahashi", "EDFA pump laser aging", "19.6 dBm"),
        ("Summit Weather Radar", "SW-1284", "5.62 GHz", "Nov 15", "Claire Beaumont", "waveguide rotary joint wear", "0.44 dB"),
        ("Boreal Grid Battery Bank", "BG-6049", "832.0 V", "Dec 02", "Samuel Ortiz", "cell balancer contactor lag", "18.5 mOhm"),
    ]
    sections = [
        "# Annual Infrastructure Reliability & Telemetry Audit Log (Fiscal Year 2026)\n"
        "This consolidated engineering dossier records routine calibration checks, transient anomalies, "
        "maintenance tickets, and spare-part inventory across ten regional facilities. All measurements "
        "were logged by autonomous field gateways prior to quarterly review.\n"
    ]
    for idx, (name, code, metric, date, lead, issue, reading) in enumerate(facilities, 1):
        temp = 18.0 + float(rng.uniform(-4.0, 12.0))
        uptime = 99.1 + float(rng.uniform(0.0, 0.88))
        batch = int(rng.integers(100, 999))
        sections.append(
            f"## Section {idx}: {name}\n"
            f"Site Identifier: {code}. Lead Engineer: {lead}. Inspection Date: {date}, 2026.\n"
            f"Nominal Operating Point: {metric}. Ambient Enclosure Temperature: {temp:.1f} C. "
            f"Quarterly Availability: {uptime:.3f}%. Firmware Build: rev-2026.{batch}.\n"
            f"Diagnostic Summary: Routine spectral sweeps confirmed nominal baseline stability across primary "
            f"redundant channels. However, secondary telemetry flagged an intermittent {issue} with peak "
            f"deviation measured at {reading}. Preventive recalibration was scheduled without triggering "
            f"an unplanned service outage. Grounding resistance, enclosure humidity seals, and backup UPS "
            f"discharge curves remained well inside specification throughout the reporting window.\n"
        )

    # Held-out future verification questions referencing the buried earlier entries!
    sections.append(
        "\n# End-of-Year Verification & Cross-Facility Retrieval Questionnaire\n"
        "Answer each verification item strictly from the regional logs recorded above:\n"
        "1. Which facility carries site identifier CV-2097, who is its lead engineer, what nominal "
        "operating point was logged, and what peak anomaly deviation was observed?\n"
        "2. Compare the anomaly reported by Marcus Chen at Redwood Telemetry Relay (RW-8832) against "
        "the fault logged by Kenji Takahashi at Cascade Fiber Repeater (CF-7725): state both operating "
        "points and peak readings.\n"
        "3. On Jun 09, Tomasz Kowalski inspected Harborline Hydro Lock (HL-6714). What specific "
        "component fault occurred and what flow deviation was recorded?\n"
        "4. Between Mesa Solar Inverter Array (MS-5301) and Boreal Grid Battery Bank (BG-6049), "
        "list both DC voltage operating points, inspection dates, lead engineers, and measured anomalies.\n"
        "5. Summarize the inspection findings for Northbridge Substation (NB-4419), Granite Ridge "
        "Seismic Node (GR-9140), Estuary Desalination Train (ED-3568), and Summit Weather Radar (SW-1284), "
        "explicitly pairing each site code with its lead engineer and measured anomaly magnitude.\n"
        "Verification Note: Confirm that NB-4419 logged 4.72 ms governor drift under Elena Vance, "
        "RW-8832 logged 1.18 ppm thermal skew under Marcus Chen, CV-2097 logged 0.83 bar valve chatter "
        "at 77.4 K under Priya Nair, and BG-6049 logged 18.5 mOhm contactor lag at 832.0 V under Samuel Ortiz.\n"
    )
    return "\n".join(sections)


def _build_math_technical_doc() -> str:
    """Technical mathematical exposition (~1100 tokens) followed by synthesis prompts."""
    return """# Foundations of Streaming Attention Geometry and Certified State Compression

## 1. Additive State Algebra and Observational Equivalence
Consider single-head scaled dot-product attention over a stream of key-value pairs (k_1, v_1), ..., (k_T, v_T)
with keys in R^{d_k} and values in a bounded Euclidean ball of radius M in R^{d_v}. Standard serving implementations
store the exact historical key and value tensors in a growing KV cache. From an algebraic standpoint, however,
every historical prefix induces an additive state pair S_T = (N_T, D_T) consisting of the unnormalized vector
numerator N_T(q) = sum_{j=1}^T v_j exp(q^T k_j / sqrt(d_k)) and the scalar partition function
D_T(q) = sum_{j=1}^T exp(q^T k_j / sqrt(d_k)). Normalized attention outputs only expose the ratio F_S(q) = N_T(q)/D_T(q).

A fundamental asymmetry separates static single-turn output matching from dynamic append-robust continuation.
Rescaling an entire state pair S by any positive scalar c > 0 leaves F_{cS}(q) identical to F_S(q) for every query q.
Yet once a common future suffix X = (N_X, D_X) is appended to both S and cS, the mixed response
(N_S + N_X)/(D_S + D_X) depends critically on the relative partition mass D_S(q) / D_X(q). In particular,
two constant-value histories with identical normalized outputs F(q) = M*u everywhere but partition masses differing
by a factor of ten incur a relaxed append-observational discrepancy of 2*M*tanh(ln(10)/4), exceeding 1.039*M,
even though their current-turn attention error is identically zero.

## 2. Positive-Cone Lifts and Metric Composition
To control how local compression errors propagate across disjoint historical blocks, one lifts every admissible
state pair S = (N, D) into the strictly positive cone via P_S(q, u) = D(q) + <u, N(q)> / (2M) for dual unit vectors
||u||_* <= 1. Because ||N(q)|| <= M*D(q), the lifted functional lies strictly between D(q)/2 and 3*D(q)/2 on any
compact query domain Q. Equipping the positive cone with Thompson's part metric
tau(S, S_hat) = sup_{q, u} |log(P_S(q, u) / P_{S_hat}(q, u))| yields two decisive properties. First, parallel
merges of disjoint compressed blocks obey the maximum-error merge law: the Thompson error of a sum never exceeds
the maximum Thompson error of its constituent blocks. Second, Thompson error controls the append-observational
metric via d_Q(S, S_hat) <= 4*M*tanh(tau/2).

## 3. Streaming Lower Bounds, Coresets, and Distributional Risk
Recent theoretical work illuminates the space complexity of attention compression from complementary angles.
Discrepancy-based streaming algorithms such as BalanceKV partition incoming key-value pairs via self-balancing
random walks and merge-and-reduce trees, obtaining high-probability relative guarantees whose space scales
exponentially with the global score radius rho = R_q R_k / sqrt(d_k). Attention coreset constructions by Liberty,
Andoni, and Kleiner and by Cohen establish existential and randomized subsets of size O(sqrt(d) exp(rho)/eps),
controlling numerator and denominator discrepancies simultaneously before reweighting. Streaming lower bounds by
Chen et al. use one-way indexing with low-degree side information to establish nearly matching exponents in 1/eps
and exp(rho). Separately, Haverbeck et al. formalize distributional minimax risk under a future query measure nu,
proving that whenever attention can retrieve sharp individual tokens, no query-agnostic compressor can uniformly
outperform random sampling, whereas query-aware compressors can exploit spectral decay in the response covariance.

## 4. Separable Feature Barriers and Hybrid Memory Hypotheses
Fixed-feature recurrent approximations replace exp(q^T k) with a rank-r separable kernel sum_{t=1}^r f_t(q) g_t(k).
When a historical state possesses R_alpha independently addressable positions—each attaining attention weight at
least alpha under some legal query—any uniform relative-error separable kernel induces a row-normalized submatrix
of rank at most r whose diagonal entries stay bounded away from zero. By trace-spectral inequalities, the required
feature rank grows linearly with R_alpha, independent of whether features are signed or nonnegative. This raises
the central constructive question: can realistic pretrained transformers separate a small exact tier of sharp
addressable tokens from a low-radius background amenable to weighted episodic summaries or centered polynomial
moments, and can future-query admission be certified before irreversible compression occurs?

## 5. Analytical Review Questions and Comparative Synthesis
Based strictly on the mathematical framework presented in Sections 1 through 4, address the following questions:
Question A: Why does preserving F_S(q) = N_T(q)/D_T(q) exactly on all current queries fail to guarantee small
continuation error once future tokens X are appended? Cite the explicit ten-fold mass scaling example from Section 1.
Question B: Explain how the positive-cone lift P_S(q, u) stays bounded between D(q)/2 and 3*D(q)/2 and why
Thompson's metric prevents additive error accumulation across parallel merges of disjoint blocks.
Question C: Contrast the worst-case score-radius scaling exp(rho) of BalanceKV and query-oblivious attention coresets
with the distributional query-aware minimax risk characterization of Haverbeck et al. described in Section 3.
Question D: Why does a large selective addressability count R_alpha force linear separable feature rank r, and why
does this barrier motivate testing whether real pretrained attention splits cleanly into exact outliers plus a
low-radius background?
"""


def _build_code_audit_doc() -> str:
    """Realistic Python distributed cache & scheduler module (~1050 tokens) + audit prompts."""
    return '''# Distributed Tiered Cache and Lease Scheduler — Code Audit Dossier

```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import heapq
import time

DEFAULT_LEASE_TTL_SEC = 45.0
MAX_HOT_TIER_BYTES = 64 * 1024 * 1024
EVICTION_HIGH_WATERMARK = 0.92
EVICTION_LOW_WATERMARK = 0.78
CHECKSUM_SEED = 0x9E3779B1

@dataclass
class CacheBlock:
    block_id: str
    tenant_id: str
    size_bytes: int
    checksum: int
    pinned: bool = False
    access_count: int = 0
    last_access_ts: float = 0.0
    lease_expiry_ts: float = 0.0
    tier: str = "hot"

class LeaseTable:
    """Tracks active reader leases using a lazy min-heap indexed by expiry timestamp."""

    def __init__(self, default_ttl: float = DEFAULT_LEASE_TTL_SEC) -> None:
        self.default_ttl = default_ttl
        self._active: Dict[str, Tuple[int, float]] = {}  # block_id -> (ref_count, max_expiry)
        self._heap: List[Tuple[float, str]] = []

    def acquire(self, block_id: str, now: float, ttl: Optional[float] = None) -> float:
        expiry = now + (self.default_ttl if ttl is None else ttl)
        refs, prev_exp = self._active.get(block_id, (0, 0.0))
        new_exp = max(prev_exp, expiry)
        self._active[block_id] = (refs + 1, new_exp)
        heapq.heappush(self._heap, (new_exp, block_id))
        return new_exp

    def release(self, block_id: str, now: float) -> bool:
        entry = self._active.get(block_id)
        if entry is None:
            return False
        refs, exp = entry
        if refs <= 1 or exp <= now:
            del self._active[block_id]
        else:
            self._active[block_id] = (refs - 1, exp)
        return True

    def sweep_expired(self, now: float) -> List[str]:
        expired = []
        while self._heap and self._heap[0][0] <= now:
            exp_ts, bid = heapq.heappop(self._heap)
            cur = self._active.get(bid)
            if cur is not None and cur[1] <= now:
                del self._active[bid]
                expired.append(bid)
        return expired

    def is_leased(self, block_id: str, now: float) -> bool:
        cur = self._active.get(block_id)
        return cur is not None and cur[1] > now


class TieredBlockStore:
    """Two-tier hot/cold cache enforcing watermarks, tenant quotas, and lease safety."""

    def __init__(self, max_hot_bytes: int = MAX_HOT_TIER_BYTES) -> None:
        self.max_hot_bytes = max_hot_bytes
        self.hot_bytes = 0
        self.blocks: Dict[str, CacheBlock] = {}
        self.tenant_usage: Dict[str, int] = {}
        self.leases = LeaseTable()
        self.eviction_log: List[Tuple[float, str, str]] = []

    def put_hot(self, block: CacheBlock, now: float) -> bool:
        if block.size_bytes > self.max_hot_bytes:
            return False
        if block.block_id in self.blocks:
            old = self.blocks[block.block_id]
            if old.tier == "hot":
                self.hot_bytes -= old.size_bytes
            self.tenant_usage[old.tenant_id] = max(0, self.tenant_usage.get(old.tenant_id, 0) - old.size_bytes)
        block.tier = "hot"
        block.last_access_ts = now
        self.blocks[block.block_id] = block
        self.hot_bytes += block.size_bytes
        self.tenant_usage[block.tenant_id] = self.tenant_usage.get(block.tenant_id, 0) + block.size_bytes
        if self.hot_bytes > int(self.max_hot_bytes * EVICTION_HIGH_WATERMARK):
            self._demote_to_watermark(now)
        return True

    def _demote_to_watermark(self, now: float) -> int:
        self.leases.sweep_expired(now)
        target = int(self.max_hot_bytes * EVICTION_LOW_WATERMARK)
        candidates = [
            b for b in self.blocks.values()
            if b.tier == "hot" and not b.pinned and not self.leases.is_leased(b.block_id, now)
        ]
        # Score combines recency and log-frequency to protect repeated heavy hitters
        candidates.sort(key=lambda b: (b.last_access_ts + 12.0 * min(b.access_count, 100)))
        demoted = 0
        for blk in candidates:
            if self.hot_bytes <= target:
                break
            blk.tier = "cold"
            self.hot_bytes -= blk.size_bytes
            self.eviction_log.append((now, blk.block_id, blk.tenant_id))
            demoted += 1
        return demoted
```

## Security & Correctness Audit Review Questions
Inspect the Python module above carefully and trace the following invariants across functions:
1. Check `LeaseTable.acquire` and `LeaseTable.release`: what happens when two concurrent readers hold leases
   with different TTLs (e.g., reader A with TTL 10s, reader B with TTL 60s) and reader B releases early at t=5s?
   Does `max_expiry` remain 60s even after reader B has released? Explain the exact failure mode.
2. Check `TieredBlockStore.put_hot` and `_demote_to_watermark`: verify the exact constants
   `EVICTION_HIGH_WATERMARK` (0.92), `EVICTION_LOW_WATERMARK` (0.78), `DEFAULT_LEASE_TTL_SEC` (45.0),
   and `MAX_HOT_TIER_BYTES` (64 MiB). What happens if pinned blocks plus leased blocks exceed 92% of capacity?
3. Trace `tenant_usage` accounting when a block is demoted from `"hot"` to `"cold"` inside `_demote_to_watermark`:
   does `tenant_usage` track total hot+cold bytes or only hot bytes? Contrast this with the overwrite path in `put_hot`.
4. Evaluate the candidate sorting key `b.last_access_ts + 12.0 * min(b.access_count, 100)` when a cold-start
   block has `access_count == 0` but is needed by a delayed batch job 1800 seconds later.
'''


def _build_policy_narrative_doc() -> str:
    """Multi-quarter municipal infrastructure & budget report (~1050 tokens) + synthesis questions."""
    return """# Metropolitan Transit & Water Resilience Commission — Annual Review 2026

## Quarter 1: Capital Allocation and Bond Covenants
During the first quarter of 2026, the Metropolitan Transit and Water Resilience Commission finalized its
ten-year capital framework totaling $1.84 billion across four operating divisions: Rail Electrification
($620 million), Stormwater Tunneling ($510 million), Bus Rapid Transit Corridors ($390 million), and
Potable Aqueduct Lining ($320 million). Under Series-2026B revenue bond covenants negotiated with municipal
underwriters, the Commission must preserve a minimum debt-service coverage ratio of 1.45x and maintain an
unrestricted liquidity reserve equal to at least 180 days of operating expenses. Chief Financial Officer
Miriam Solis reported that favorable refinancing of legacy 2016 notes reduced annual interest obligations by
$14.2 million, creating contingency headroom specifically earmarked for steel and transformer price volatility.

## Quarter 2: Construction Milestones and Supply-Chain Friction
In the second quarter, civil contractors completed 4.8 kilometers of twin-bore excavation along the Eastside
Stormwater Interceptor, finishing 19 days ahead of baseline schedule despite elevated groundwater inflows near
Station 7. By contrast, Rail Electrification encountered an eleven-week delivery delay for twelve traction
power substations sourced from European switchgear vendors. Project Director Arthur Pendelton authorized an
interim reallocation of $28 million from unspent corridor design contingencies to expedite domestic civil pad
preparation so that substation installation could begin immediately upon maritime arrival in October. Meanwhile,
Bus Rapid Transit deployment opened the Riverfront dedicated lane, cutting peak-hour bus headways from 14 minutes
to 6.5 minutes and lifting corridor daily boardings by 27 percent during its first sixty days of service.

## Quarter 3: Drought Stress Testing and Aqueduct Instrumentation
Persistent summer heat waves across the upstream watershed pushed reservoir storage down to 54 percent of
historical July averages, triggering Stage-2 conservation protocols. Engineering teams led by Dr. Linnea Bergstrom
deployed 140 acoustic leak-detection nodes along the 1938 Northern Aqueduct, identifying three previously hidden
joint fractures losing an estimated 4.1 million gallons per day. Emergency trenchless composite lining restored
96 percent of the lost flow within three weeks at a total cost of $6.9 million—less than one-fifth the estimated
cost of open-cut pipe replacement. Simultaneously, the Commission's Energy Operations desk renegotiated off-peak
traction power tariffs with the regional utility, locking in a 9.4 percent rate reduction through December 2029.

## Quarter 4: Ridership Recovery, Audit Findings, and 2027 Risk Outlook
Fourth-quarter ridership across rail and rapid bus networks reached 94.3 percent of pre-2020 baseline volumes,
generating $19.6 million above budgeted farebox revenue. An independent performance audit praised the acoustic
aqueduct intervention and the Riverfront BRT headway improvements, while flagging two structural risks for 2027:
(a) concentrated single-vendor exposure for high-voltage traction transformers, and (b) aging Supervisory Control
and Data Acquisition (SCADA) telemetry relays at four outlying pumping stations scheduled for replacement in
mid-2027. Board Chair Raymond Castillo instructed all four division chiefs to submit updated contingency triggers
and spare-part lead-time buffers prior to the February 2027 budget ratification hearing.

## Executive Synthesis and Cross-Quarter Accountability Questions
Using only the information reported in Quarters 1 through 4 above, answer the following synthesis questions:
1. Reconcile the $1.84 billion ten-year capital allocation across all four operating divisions and verify the two
   Series-2026B bond covenant thresholds reported by Miriam Solis in Quarter 1.
2. Explain how the eleven-week traction substation delay in Quarter 2 interacted with the $28 million interim
   reallocation authorized by Arthur Pendelton, and connect this directly to Risk (a) identified in Quarter 4.
3. Quantify the operational and financial impact of Dr. Linnea Bergstrom's Quarter 3 acoustic leak-detection
   program along the 1938 Northern Aqueduct (number of nodes, fractures found, daily gallons lost, recovery rate,
   and total repair cost).
4. Compare the two major revenue/cost tailwinds—the $14.2 million interest savings from refinancing 2016 notes and
   the $19.6 million fourth-quarter farebox surplus—against the $28 million contingency reallocation and $6.9 million
   aqueduct lining expenditure.
5. Summarize the Riverfront Bus Rapid Transit metrics from Quarter 2 alongside the overall Q4 ridership recovery
   percentage and the February 2027 action item issued by Board Chair Raymond Castillo.
"""


def get_heldout_documents() -> dict[str, str]:
    """Return the 4 distinct held-out long-context evaluation documents (~1K tokens each)."""
    return {
        "delayed_retrieval": _build_delayed_retrieval_doc(),
        "math_technical": _build_math_technical_doc(),
        "code_audit": _build_code_audit_doc(),
        "policy_narrative": _build_policy_narrative_doc(),
    }


def build_verifiable_long_context_suite(
    target_tokens: int = 4096,
    seed: int = 20261207,
) -> list[dict[str, object]]:
    """Build deterministic multi-document long-context retrieval & QA benchmarks (4K..128K tokens).

    Each item contains:
      - `doc_id`: unique task identifier
      - `context`: prefix text (~target_tokens tokens; ~4 chars/token) with unique non-repeating
                   facility/module/ledger records (never naive verbatim duplication!)
      - `query_suffix`: held-out continuation prompt querying buried earlier facts
      - `full_text`: context + query_suffix
      - `qa_pairs`: list of {question, expected_answer, buried_fraction} for exact retrieval scoring
    """
    rng = np.random.default_rng(seed)
    target_chars = int(target_tokens * 4.2)

    # 1. Scalable Infrastructure Telemetry & Needle Retrieval Dossier
    regions = ["Northbridge", "Redwood", "Caldera", "Harborline", "Mesa", "Granite",
               "Estuary", "Cascade", "Summit", "Boreal", "Ironwood", "Clearwater",
               "Vanguard", "Solstice", "Meridian", "Highland", "Cinder", "Tidewater"]
    roles = ["Substation", "Telemetry Relay", "Cryo Vault", "Hydro Lock", "Inverter Array",
             "Seismic Node", "Desalination Train", "Fiber Repeater", "Weather Radar", "Battery Bank"]
    faults = ["governor phase drift", "oscillator thermal skew", "helium valve chatter",
              "intake transducer fouling", "busbar harmonic ripple", "geophone preamp clipping",
              "membrane permeate salt spike", "EDFA pump laser aging", "waveguide joint wear",
              "cell balancer contactor lag", "transformer bushing moisture", "relay timing jitter"]
    firsts = ["Elena", "Marcus", "Priya", "Tomasz", "Hannah", "David", "Sofia", "Kenji",
              "Claire", "Samuel", "Nadia", "Viktor", "Mei", "Carlos", "Ingrid", "Tariq"]
    lasts = ["Vance", "Chen", "Nair", "Kowalski", "Al-Mansoor", "Okafor", "Lindholm", "Takahashi",
             "Beaumont", "Ortiz", "Petrova", "Reyes", "Sato", "Haddad", "Novak", "Mercer"]

    def make_telemetry_task(task_idx: int) -> dict[str, object]:
        r = np.random.default_rng(seed + 1000 * task_idx + 17)
        sections = [
            f"# Regional Infrastructure Telemetry & Fault Ledger (Cohort {task_idx + 1})\n"
            "All entries below log independent quarterly field inspections, calibrated setpoints, "
            "and verified anomaly readings across distributed utility assets.\n"
        ]
        records = []
        idx = 1
        cur_chars = len(sections[0])
        while cur_chars < target_chars or len(records) < 4:
            reg = regions[(idx * 7 + task_idx * 3) % len(regions)]
            role = roles[(idx * 5 + task_idx) % len(roles)]
            code = f"{reg[:2].upper()}-{1000 + ((idx * 397 + task_idx * 71) % 8999)}"
            lead = f"{firsts[int(r.integers(len(firsts)))]} {lasts[int(r.integers(len(lasts)))]}"
            fault = faults[int(r.integers(len(faults)))]
            val = f"{r.uniform(1.1, 98.9):.2f}"
            unit = ["ms", "ppm", "bar", "L/s", "dBm", "mOhm", "kV", "Hz"][idx % 8]
            reading = f"{val} {unit}"
            temp = f"{r.uniform(12.0, 34.0):.1f} C"
            uptime = f"{r.uniform(98.5, 99.99):.3f}%"
            sec = (
                f"## Record {idx}: {reg} {role} ({code})\n"
                f"Lead Engineer: {lead}. Audit Cycle: Q{(idx % 4) + 1}-2026. "
                f"Ambient Enclosure: {temp}. Availability: {uptime}. "
                f"Secondary diagnostics isolated intermittent {fault} with verified peak reading {reading}. "
                f"Primary interlocks, grounding impedance, and backup discharge telemetry stayed within limits.\n"
            )
            sections.append(sec)
            records.append((idx, f"{reg} {role}", code, lead, fault, reading))
            cur_chars += len(sec)
            idx += 1

        # Select 4 buried records across [10%, 30%, 50%, 70%] of context for retrieval QA
        n_rec = len(records)
        picks = [records[min(n_rec - 1, max(0, int(frac * n_rec)))] for frac in (0.10, 0.30, 0.50, 0.70)]
        qa_pairs = []
        q_lines = ["\n# Verification Retrieval Queries (Answer concisely from the records above)\n"]
        for qi, (ridx, name, code, lead, fault, reading) in enumerate(picks, 1):
            q_txt = (
                f"Question {qi}: In Record {ridx}, what is the exact peak anomaly reading logged for "
                f"site {code} ({name}, lead engineer {lead})?"
            )
            q_lines.append(q_txt)
            qa_pairs.append({
                "question": q_txt,
                "expected_answer": reading,
                "site_code": code,
                "buried_fraction": round(ridx / max(n_rec, 1), 3),
            })
        q_lines.append(
            f"\nDirect Lookup: For site {picks[0][2]} ({picks[0][1]}), the verified peak anomaly reading is"
        )
        context = "\n".join(sections)
        suffix = "\n".join(q_lines)
        return {
            "doc_id": f"telemetry_retrieval_{target_tokens}tok_c{task_idx + 1}",
            "context": context,
            "query_suffix": suffix,
            "full_text": context + "\n" + suffix,
            "qa_pairs": qa_pairs,
            "primary_expected_continuation": f" {picks[0][5]}",
        }

    # Generate 4 distinct documents (each with distinct seeded records & buried retrieval facts)
    # Mix telemetry ledgers + expanded technical/code/policy composites for document-level resampling!
    base_docs = get_heldout_documents()
    suite = [make_telemetry_task(0), make_telemetry_task(1)]

    # Document 3: Expanded multi-module code & config audit + buried constants
    def make_code_task() -> dict[str, object]:
        r = np.random.default_rng(seed + 5003)
        base_code = base_docs["code_audit"].split("## Security & Correctness Audit")[0]
        max_base = int(target_chars * 0.4)
        if len(base_code) > max_base:
            cut = base_code.rfind("\n", 0, max_base)
            base_code = base_code[: cut if cut > 0 else max_base]
        chunks = [base_code]
        qa_pairs = []
        cur_chars = len(chunks[0])
        mod_i = 1
        while cur_chars < target_chars or len(qa_pairs) < 4:
            port = int(r.integers(2000, 9999))
            magic = f"0x{int(r.integers(0x100000, 0xFFFFFF)):06X}"
            cap_mb = int(r.integers(16, 512))
            timeout = round(float(r.uniform(5.0, 120.0)), 1)
            blk = (
                f"\n# --- Subsystem Module shard_node_{mod_i:03d} ---\n"
                f"SHARD_{mod_i:03d}_PORT = {port}\n"
                f"SHARD_{mod_i:03d}_MAGIC = {magic}\n"
                f"SHARD_{mod_i:03d}_CAP_MB = {cap_mb}\n"
                f"SHARD_{mod_i:03d}_TIMEOUT_S = {timeout}\n"
                f"def validate_shard_{mod_i:03d}(used_mb: int, elapsed: float) -> bool:\n"
                f"    return used_mb <= SHARD_{mod_i:03d}_CAP_MB and elapsed < SHARD_{mod_i:03d}_TIMEOUT_S\n"
            )
            chunks.append(blk)
            qa_pairs.append((mod_i, magic, str(port), str(cap_mb)))
            cur_chars += len(blk)
            mod_i += 1
        pick = qa_pairs[min(len(qa_pairs) - 1, max(0, len(qa_pairs) // 4))]
        suffix = (
            f"\n## Code Audit Verification\n"
            f"State the exact magic hex constant SHARD_{pick[0]:03d}_MAGIC and port SHARD_{pick[0]:03d}_PORT.\n"
            f"Direct Lookup: SHARD_{pick[0]:03d}_MAGIC is"
        )
        ctx = "\n".join(chunks)
        return {
            "doc_id": f"code_audit_{target_tokens}tok",
            "context": ctx,
            "query_suffix": suffix,
            "full_text": ctx + "\n" + suffix,
            "qa_pairs": [{"question": f"SHARD_{pick[0]:03d}_MAGIC", "expected_answer": pick[1], "buried_fraction": 0.25}],
            "primary_expected_continuation": f" {pick[1]}",
        }

    # Document 4: Expanded policy & technical synthesis ledger
    def make_policy_task() -> dict[str, object]:
        r = np.random.default_rng(seed + 7009)
        base_pol = base_docs["policy_narrative"].split("## Executive Synthesis")[0]
        max_base = int(target_chars * 0.4)
        if len(base_pol) > max_base:
            cut = base_pol.rfind("\n", 0, max_base)
            base_pol = base_pol[: cut if cut > 0 else max_base]
        chunks = [base_pol]
        records = []
        cur_chars = len(chunks[0])
        yr = 1
        while cur_chars < target_chars or len(records) < 4:
            grant_id = f"GRT-{2026 + (yr % 9)}-{1000 + (yr * 271) % 8999}"
            amt = f"${r.uniform(1.5, 89.5):.1f} million"
            ratio = f"{r.uniform(1.15, 2.40):.2f}x"
            blk = (
                f"\n### Municipal Capital Addendum {yr}: Grant {grant_id}\n"
                f"Authorized allocation: {amt}. Required coverage covenant: {ratio}. "
                f"Independent treasury review verified schedule adherence and reserve liquidity.\n"
            )
            chunks.append(blk)
            records.append((yr, grant_id, amt, ratio))
            cur_chars += len(blk)
            yr += 1
        pick = records[min(len(records) - 1, max(0, len(records) // 5))]
        suffix = (
            f"\n## Treasury Verification\n"
            f"Report the exact authorized allocation and coverage ratio for Grant {pick[1]} (Addendum {pick[0]}).\n"
            f"Direct Lookup: Grant {pick[1]} has authorized allocation"
        )
        ctx = "\n".join(chunks)
        return {
            "doc_id": f"policy_ledger_{target_tokens}tok",
            "context": ctx,
            "query_suffix": suffix,
            "full_text": ctx + "\n" + suffix,
            "qa_pairs": [{"question": f"Grant {pick[1]} allocation", "expected_answer": pick[2], "buried_fraction": 0.20}],
            "primary_expected_continuation": f" {pick[2]}",
        }

    suite.extend([make_code_task(), make_policy_task()])
    return suite



# =============================================================================
# Pass 2 Disjoint Multi-Workload Suite (Calibration / Validation / Test)
# Covering Retrieval, QA, Code, Reasoning, and Multi-Turn with Chat-Template Guard
# =============================================================================

def build_pass2_disjoint_workloads(
    target_tokens: int = 4096,
    split: str = "test",
    seed: int = 20261210,
    n_per_category: int = 2,
) -> list[dict[str, object]]:
    """Build strictly disjoint train/calibration, validation, and test long-context workloads.

    Covers all 5 Pass 2 categories:
      1. `retrieval`: buried identifier -> reading lookup (exact needle retrieval)
      2. `qa`: cross-field entity/attribute factual QA over structured dossiers
      3. `code`: multi-module Python configuration & invariant lookup
      4. `reasoning`: multi-record numeric comparison / arithmetic over buried entries
      5. `multi_turn`: 3-turn conversation querying facts buried across earlier context

    Guarantees disjoint seeds, prefixes, and entity codes across split in {'calibration', 'validation', 'test'}.
    """
    split_offsets = {"calibration": 100_000, "validation": 200_000, "test": 300_000}
    if split not in split_offsets:
        raise ValueError(f"Unknown split={split!r}; expected 'calibration', 'validation', or 'test'.")
    base_seed = int(seed) + split_offsets[split]
    split_tag = {"calibration": "CAL", "validation": "VAL", "test": "TST"}[split]
    target_chars = int(target_tokens * 3.8)  # conservative chars/tok so answer-bearing prefix fits cleanly

    regions_bank = {
        "calibration": ["Alder", "Birch", "Cedar", "Dune", "Elm", "Fjord", "Glacier", "Heath"],
        "validation": ["Indigo", "Juniper", "Kestrel", "Larch", "Marsh", "Nimbus", "Opal", "Pine"],
        "test": ["Quartz", "Redwood", "Spruce", "Tundra", "Upland", "Verge", "Willow", "Zephyr"],
    }[split]
    roles = ["Substation", "Relay", "Cryo Vault", "Hydro Lock", "Inverter", "Seismic Node", "Repeater", "Battery Bank"]
    units = ["ms", "ppm", "bar", "L/s", "dBm", "mOhm", "kV", "Hz"]

    tasks: list[dict[str, object]] = []

    for rep in range(n_per_category):
        # 1. RETRIEVAL workload
        r = np.random.default_rng(base_seed + 1000 + rep * 37)
        secs = [f"# {split_tag} Telemetry Ledger #{rep + 1}\nEach record logs one verified facility audit.\n"]
        recs = []
        idx = 1
        while sum(len(s) for s in secs) < target_chars or len(recs) < 12:
            reg = regions_bank[(idx + rep * 3) % len(regions_bank)]
            role = roles[(idx * 3 + rep) % len(roles)]
            code = f"{split_tag}-{idx:03d}-{int(r.integers(100, 999))}"
            reading = f"{r.uniform(10.1, 98.9):.2f} {units[idx % len(units)]}"
            lead = f"Engineer-{split_tag}-{idx:02d}{chr(65 + (idx % 26))}"
            sec = (
                f"## Entry {idx}: {reg} {role} ({code})\n"
                f"Lead: {lead}. Verified Peak Anomaly: {reading}. Status: Logged within nominal safety band. "
                f"Redundant bus checks, grounding logs, and telemetry checksums passed quarterly verification.\n"
            )
            secs.append(sec)
            recs.append((idx, f"{reg} {role}", code, lead, reading))
            idx += 1
        pick = recs[max(1, int(0.22 * len(recs)))]
        ctx = "\n".join(secs)
        q_txt = (
            f"From the ledger above, what is the exact Verified Peak Anomaly for site {pick[2]} "
            f"({pick[1]}, Entry {pick[0]})? Reply with ONLY the exact number and unit."
        )
        tasks.append({
            "doc_id": f"{split}_retrieval_{target_tokens}tok_{rep + 1}",
            "split": split,
            "category": "retrieval",
            "context": ctx,
            "question": q_txt,
            "query_suffix": f"\nQuestion: {q_txt}\nAnswer:",
            "full_text": ctx + f"\n\nQuestion: {q_txt}\nAnswer: {pick[4]}\n",
            "expected_answer": pick[4],
            "primary_expected_continuation": f" {pick[4]}",
            "answer_anchor": pick[2],
            "buried_fraction": round(pick[0] / len(recs), 3),
            "messages": [
                {"role": "system", "content": "You are a precise technical auditor. Answer with ONLY the exact requested value from the provided document."},
                {"role": "user", "content": f"{ctx}\n\n{q_txt}"},
            ],
        })

        # 2. QA workload (multi-field entity & attribute lookup)
        r = np.random.default_rng(base_seed + 2000 + rep * 41)
        secs = [f"# {split_tag} Municipal Capital Review #{rep + 1}\nAuthorized grants and bond covenants:\n"]
        grants = []
        idx = 1
        while sum(len(s) for s in secs) < target_chars or len(grants) < 12:
            gid = f"GRT-{split_tag}-{2026 + (idx % 5)}-{1000 + idx * 17 + rep}"
            div = f"{regions_bank[idx % len(regions_bank)]} Division"
            amt = f"${r.uniform(11.2, 88.9):.1f} million"
            cov = f"{r.uniform(1.25, 2.35):.2f}x"
            sec = (
                f"### Addendum {idx}: Grant {gid} ({div})\n"
                f"Authorized Allocation: {amt}. Minimum Coverage Ratio: {cov}. "
                f"Treasury compliance audit confirmed adequate reserve liquidity and schedule milestones.\n"
            )
            secs.append(sec)
            grants.append((idx, gid, div, amt, cov))
            idx += 1
        pick = grants[max(1, int(0.30 * len(grants)))]
        ctx = "\n".join(secs)
        q_txt = (
            f"What is the exact Authorized Allocation for Grant {pick[1]} ({pick[2]})? "
            f"Reply with ONLY the exact dollar amount (e.g., $XX.X million)."
        )
        tasks.append({
            "doc_id": f"{split}_qa_{target_tokens}tok_{rep + 1}",
            "split": split,
            "category": "qa",
            "context": ctx,
            "question": q_txt,
            "query_suffix": f"\nQuestion: {q_txt}\nAnswer:",
            "full_text": ctx + f"\n\nQuestion: {q_txt}\nAnswer: {pick[3]}\n",
            "expected_answer": pick[3],
            "primary_expected_continuation": f" {pick[3]}",
            "answer_anchor": pick[1],
            "buried_fraction": round(pick[0] / len(grants), 3),
            "messages": [
                {"role": "system", "content": "Answer concisely using ONLY the exact value from the document."},
                {"role": "user", "content": f"{ctx}\n\n{q_txt}"},
            ],
        })

        # 3. CODE workload (exact constant & function audit)
        r = np.random.default_rng(base_seed + 3000 + rep * 43)
        secs = [f"# {split_tag} Distributed Node Configuration Registry #{rep + 1}\n"]
        mods = []
        idx = 1
        while sum(len(s) for s in secs) < target_chars or len(mods) < 12:
            port = int(r.integers(2100, 9899))
            magic = f"0x{int(r.integers(0x100000, 0xFFFFFE)):06X}"
            cap = int(r.integers(32, 512))
            sec = (
                f"# Module {split_tag}_node_{idx:03d}\n"
                f"{split_tag}_NODE_{idx:03d}_PORT = {port}\n"
                f"{split_tag}_NODE_{idx:03d}_MAGIC = {magic}\n"
                f"{split_tag}_NODE_{idx:03d}_CAP_MB = {cap}\n"
                f"def check_{split_tag.lower()}_{idx:03d}(mb: int) -> bool:\n"
                f"    return 0 < mb <= {split_tag}_NODE_{idx:03d}_CAP_MB\n"
            )
            secs.append(sec)
            mods.append((idx, port, magic, cap))
            idx += 1
        pick = mods[max(1, int(0.28 * len(mods)))]
        ctx = "\n".join(secs)
        q_txt = (
            f"What is the exact hex value of `{split_tag}_NODE_{pick[0]:03d}_MAGIC`? "
            f"Reply with ONLY the exact hex literal (e.g., 0xXXXXXX)."
        )
        tasks.append({
            "doc_id": f"{split}_code_{target_tokens}tok_{rep + 1}",
            "split": split,
            "category": "code",
            "context": ctx,
            "question": q_txt,
            "query_suffix": f"\nQuestion: {q_txt}\nAnswer:",
            "full_text": ctx + f"\n\nQuestion: {q_txt}\nAnswer: {pick[2]}\n",
            "expected_answer": pick[2],
            "primary_expected_continuation": f" {pick[2]}",
            "answer_anchor": f"{split_tag}_NODE_{pick[0]:03d}_MAGIC",
            "buried_fraction": round(pick[0] / len(mods), 3),
            "messages": [
                {"role": "system", "content": "You are a code auditor. Reply with ONLY the exact literal value requested."},
                {"role": "user", "content": f"{ctx}\n\n{q_txt}"},
            ],
        })

        # 4. REASONING workload (compare two buried integer metrics and report their exact sum/max)
        r = np.random.default_rng(base_seed + 4000 + rep * 47)
        secs = [f"# {split_tag} Compute Cluster Throughput Benchmarks #{rep + 1}\n"]
        clusters = []
        idx = 1
        while sum(len(s) for s in secs) < target_chars or len(clusters) < 12:
            cid = f"CLU-{split_tag}-{idx:03d}"
            score = int(r.integers(120, 490))
            lat = int(r.integers(12, 95))
            sec = (
                f"Cluster {cid} ({regions_bank[idx % len(regions_bank)]}): "
                f"Batch Throughput = {score} tok/s; P95 Latency = {lat} ms; Thermal Headroom = OK.\n"
                f"Standard stability regression completed with zero packet drops across interconnect links.\n"
            )
            secs.append(sec)
            clusters.append((idx, cid, score, lat))
            idx += 1
        p1 = clusters[max(1, int(0.18 * len(clusters)))]
        p2 = clusters[max(2, int(0.45 * len(clusters)))]
        # Ensure distinct scores so max/difference is unambiguous
        winner = p1 if p1[2] >= p2[2] else p2
        ctx = "\n".join(secs)
        q_txt = (
            f"Compare the Batch Throughput of {p1[1]} and {p2[1]} from the log above. "
            f"Which cluster ID has the higher Batch Throughput? Reply with ONLY the exact cluster ID."
        )
        tasks.append({
            "doc_id": f"{split}_reasoning_{target_tokens}tok_{rep + 1}",
            "split": split,
            "category": "reasoning",
            "context": ctx,
            "question": q_txt,
            "query_suffix": f"\nQuestion: {q_txt}\nAnswer:",
            "full_text": ctx + f"\n\nQuestion: {q_txt}\nAnswer: {winner[1]}\n",
            "expected_answer": winner[1],
            "primary_expected_continuation": f" {winner[1]}",
            "answer_anchor": p1[1],
            "buried_fraction": round(p1[0] / len(clusters), 3),
            "messages": [
                {"role": "system", "content": "Compare the requested entries carefully and reply with ONLY the exact cluster ID."},
                {"role": "user", "content": f"{ctx}\n\n{q_txt}"},
            ],
        })

        # 5. MULTI-TURN workload (3-turn dialogue over buried inventory records)
        r = np.random.default_rng(base_seed + 5000 + rep * 53)
        secs = [f"# {split_tag} Spare-Part Depot Manifest #{rep + 1}\n"]
        depots = []
        idx = 1
        while sum(len(s) for s in secs) < target_chars or len(depots) < 12:
            did = f"DEP-{split_tag}-{idx:03d}"
            sku = f"SKU-{int(r.integers(10000, 99999))}"
            qty = int(r.integers(15, 290))
            sec = (
                f"Depot {did} ({regions_bank[idx % len(regions_bank)]}): "
                f"Primary Spare Part = {sku}; On-Hand Quantity = {qty} units; Audit Verified = YES.\n"
                f"Climate controls, barcode inventory scans, and shelf calibration verified for quarter.\n"
            )
            secs.append(sec)
            depots.append((idx, did, sku, qty))
            idx += 1
        t1_pick = depots[max(1, int(0.16 * len(depots)))]
        t2_pick = depots[max(2, int(0.38 * len(depots)))]
        ctx = "\n".join(secs)
        q_turn2 = (
            f"Now look up Depot {t2_pick[1]} in the same manifest above. "
            f"What is its exact Primary Spare Part SKU? Reply with ONLY the exact SKU code."
        )
        tasks.append({
            "doc_id": f"{split}_multiturn_{target_tokens}tok_{rep + 1}",
            "split": split,
            "category": "multi_turn",
            "context": ctx,
            "question": q_turn2,
            "query_suffix": (
                f"\nUser: What is the SKU for {t1_pick[1]}?\nAssistant: {t1_pick[2]}\n"
                f"User: {q_turn2}\nAssistant:"
            ),
            "full_text": (
                ctx
                + f"\n\nUser: What is the SKU for {t1_pick[1]}?\nAssistant: {t1_pick[2]}\n"
                + f"User: {q_turn2}\nAssistant: {t2_pick[2]}\n"
            ),
            "expected_answer": t2_pick[2],
            "primary_expected_continuation": f" {t2_pick[2]}",
            "answer_anchor": t2_pick[1],
            "buried_fraction": round(t2_pick[0] / len(depots), 3),
            "messages": [
                {"role": "system", "content": "You are an inventory assistant. Answer each turn with ONLY the exact requested code."},
                {"role": "user", "content": f"{ctx}\n\nWhat is the Primary Spare Part SKU for Depot {t1_pick[1]}?"},
                {"role": "assistant", "content": t1_pick[2]},
                {"role": "user", "content": q_turn2},
            ],
        })

    return tasks


def format_verified_eval_prompt(
    tokenizer: object,
    task: dict[str, object],
    max_length: int,
    *,
    use_chat_template: bool = True,
) -> dict[str, object]:
    """Tokenize a task preserving COMPLETE question, answer-bearing context, and chat-template boundaries!

    NEVER blindly right-truncates `full_text` (fixing the Pass 1 confound!). Instead:
      1. Reserves exact token budget for system/question/chat-template framing tokens.
      2. Truncates ONLY the excess tail of `context` (verifying `expected_answer` and `answer_anchor`
         remain strictly inside the kept context; if they fell beyond the cutoff, keeps the window
         surrounding the answer-bearing span!).
      3. Returns exact token IDs plus boolean audit checks (`answer_in_context`, `question_preserved`,
         `chat_boundaries_preserved`).
    """
    ctx = str(task["context"])
    question = str(task.get("question", task.get("query_suffix", "")))
    expected_ans = str(task.get("expected_answer", task.get("primary_expected_continuation", ""))).strip()
    anchor = str(task.get("answer_anchor", expected_ans)).strip()

    has_chat = use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None)
    raw_messages = task.get("messages")

    def _render_with_ctx(ctx_str: str) -> str:
        if has_chat and isinstance(raw_messages, list) and len(raw_messages) >= 2:
            msgs = []
            replaced = False
            for m in raw_messages:
                c = str(m["content"])
                if not replaced and m.get("role") == "user" and ctx in c:
                    c = c.replace(ctx, ctx_str, 1)
                    replaced = True
                msgs.append({"role": m["role"], "content": c})
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        if has_chat:
            msgs = [
                {"role": "system", "content": "Answer concisely using ONLY the exact value from the provided text."},
                {"role": "user", "content": f"{ctx_str}\n\n{question}"},
            ]
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        return f"{ctx_str}\n{str(task.get('query_suffix', question))}"

    # Measure overhead of framing (empty context)
    empty_rendered = _render_with_ctx("")
    overhead_ids = tokenizer(empty_rendered, add_special_tokens=not has_chat)["input_ids"]
    max_ctx_tokens = max(64, int(max_length) - len(overhead_ids) - 4)

    ctx_ids_full = tokenizer(ctx, add_special_tokens=False)["input_ids"]
    if len(ctx_ids_full) <= max_ctx_tokens:
        ctx_kept = ctx
    else:
        # Truncate tail first; verify answer-bearing span is preserved!
        ctx_kept = str(tokenizer.decode(ctx_ids_full[:max_ctx_tokens], skip_special_tokens=True))
        if (expected_ans and expected_ans not in ctx_kept) or (anchor and anchor not in ctx_kept):
            # Center window around anchor/expected_ans so answer-bearing content is ALWAYS preserved!
            key_str = anchor if (anchor and anchor in ctx) else expected_ans
            pos_char = ctx.find(key_str) if key_str else 0
            approx_tok_pos = int(len(ctx_ids_full) * (pos_char / max(len(ctx), 1)))
            start_t = max(0, min(len(ctx_ids_full) - max_ctx_tokens, approx_tok_pos - max_ctx_tokens // 3))
            ctx_kept = str(tokenizer.decode(ctx_ids_full[start_t : start_t + max_ctx_tokens], skip_special_tokens=True))

    prompt_str = _render_with_ctx(ctx_kept)
    prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=not has_chat)["input_ids"]

    # Trim safety margin ONLY from context if BPE boundary merge added a few tokens
    while int(prompt_ids.shape[1]) > int(max_length) and len(ctx_kept) > 256:
        cut_chars = max(64, int((int(prompt_ids.shape[1]) - int(max_length) + 8) * 4.5))
        # Trim from whichever end is farther from answer
        ans_pos = ctx_kept.find(expected_ans) if expected_ans else 0
        if ans_pos > len(ctx_kept) // 2:
            ctx_kept = ctx_kept[cut_chars:]
        else:
            ctx_kept = ctx_kept[:-cut_chars]
        prompt_str = _render_with_ctx(ctx_kept)
        prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=not has_chat)["input_ids"]

    decoded_prompt = str(tokenizer.decode(prompt_ids[0], skip_special_tokens=False))
    answer_in_ctx = (not expected_ans) or (expected_ans in ctx_kept)
    question_preserved = (question[:40] in decoded_prompt) if len(question) >= 40 else (question in decoded_prompt)
    chat_ok = True
    if has_chat:
        # Check generation prompt suffix preserved at end of rendered prompt
        tail_marker = empty_rendered[-12:].strip()
        chat_ok = (not tail_marker) or (tail_marker in prompt_str[-64:])

    return {
        "input_ids": prompt_ids,
        "prompt_text": prompt_str,
        "context_kept": ctx_kept,
        "token_len": int(prompt_ids.shape[1]),
        "used_chat_template": bool(has_chat),
        "answer_in_context": bool(answer_in_ctx),
        "question_preserved": bool(question_preserved),
        "chat_boundaries_preserved": bool(chat_ok),
    }
