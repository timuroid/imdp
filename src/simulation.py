"""
Discrete-event simulation of a corporate AI platform request-processing pipeline (SimPy).

Pipeline:
  Source -> (optional) Parser -> Prompt Builder -> DLP check
    Allowed -> LLM-proxy/DMZ -> External LLM (TTFT + completion)
    Quarantined -> Moderation -> (Allow/Forbid) -> LLM or stop
    Forbidden -> stop

Time unit: seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import math
import random

import simpy


@dataclass(frozen=True)
class ServiceParams:
    # Parsing
    parse_mean_s: float = 5.0
    parse_sigma: float = 0.6  # lognormal sigma

    # Prompt builder
    prompt_mean_s: float = 0.4
    prompt_sigma: float = 0.35  # lognormal sigma

    # DLP
    dlp_text_mean_s: float = 1.2
    dlp_file_mean_s: float = 2.8
    dlp_sigma: float = 0.55  # lognormal sigma

    # Moderation
    moderation_mean_s: float = 25.0
    moderation_sigma: float = 0.7  # lognormal sigma

    # LLM (provider side, not including queue waiting)
    llm_ttft_shift_s: float = 2.0
    llm_ttft_mean_s: float = 10.0
    llm_ttft_sigma: float = 0.9  # lognormal sigma

    llm_gen_shift_s: float = 3.0
    llm_gen_mean_s: float = 20.0
    llm_gen_sigma: float = 0.8  # lognormal sigma


@dataclass(frozen=True)
class VerdictParams:
    p_allowed: float = 0.85
    p_quarantined: float = 0.10
    p_forbidden: float = 0.05

    p_quarantine_allow_after_moderation: float = 0.60


@dataclass(frozen=True)
class ArrivalProfile:
    """Piecewise-constant arrival rate λ(t) [req/s]."""
    base_lambda: float  # req/s
    enable_daily_peaks: bool = False
    peak_multiplier: float = 2.0
    peak_start_s: float = 8 * 3600  # 08:00
    peak_end_s: float = 11 * 3600   # 11:00
    day_length_s: float = 24 * 3600

    def rate(self, t_s: float) -> float:
        lam = self.base_lambda
        if not self.enable_daily_peaks:
            return lam
        t_day = t_s % self.day_length_s
        if self.peak_start_s <= t_day < self.peak_end_s:
            return lam * self.peak_multiplier
        return lam


@dataclass(frozen=True)
class SimConfig:
    # Time
    sim_time_s: float = 6 * 3600          # total horizon
    warmup_s: float = 1 * 3600            # do not count stats before this time
    monitor_interval_s: float = 1.0       # resource monitoring step

    # Workload
    arrival: ArrivalProfile = ArrivalProfile(base_lambda=0.08, enable_daily_peaks=False)
    p_has_file: float = 0.20

    # SLA
    ttft_sla_s: float = 60.0

    # Resources (capacities)
    parser_workers: int = 2
    dlp_workers: int = 2
    moderation_workers: int = 1
    llm_requesters: int = 2

    # Behavior
    service: ServiceParams = ServiceParams()
    verdicts: VerdictParams = VerdictParams()


# -----------------------------
# Utilities: distributions
# -----------------------------

def _lognorm_from_mean_sigma(rng: random.Random, mean: float, sigma: float) -> float:
    """
    Generate lognormal with given mean (approx) and shape sigma (std of underlying normal).
    """
    mean = max(mean, 1e-9)
    mu = math.log(mean) - (sigma ** 2) / 2.0
    return rng.lognormvariate(mu, sigma)


def sample_parse_time(rng: random.Random, sp: ServiceParams) -> float:
    return _lognorm_from_mean_sigma(rng, sp.parse_mean_s, sp.parse_sigma)


def sample_prompt_time(rng: random.Random, sp: ServiceParams) -> float:
    return _lognorm_from_mean_sigma(rng, sp.prompt_mean_s, sp.prompt_sigma)


def sample_dlp_time(rng: random.Random, sp: ServiceParams, has_file: bool) -> float:
    mean = sp.dlp_file_mean_s if has_file else sp.dlp_text_mean_s
    return _lognorm_from_mean_sigma(rng, mean, sp.dlp_sigma)


def sample_moderation_time(rng: random.Random, sp: ServiceParams) -> float:
    return _lognorm_from_mean_sigma(rng, sp.moderation_mean_s, sp.moderation_sigma)


def sample_llm_ttft_service(rng: random.Random, sp: ServiceParams) -> float:
    return sp.llm_ttft_shift_s + _lognorm_from_mean_sigma(rng, sp.llm_ttft_mean_s, sp.llm_ttft_sigma)


def sample_llm_gen_service(rng: random.Random, sp: ServiceParams) -> float:
    return sp.llm_gen_shift_s + _lognorm_from_mean_sigma(rng, sp.llm_gen_mean_s, sp.llm_gen_sigma)


def draw_verdict(rng: random.Random, vp: VerdictParams) -> str:
    u = rng.random()
    if u < vp.p_allowed:
        return "Allowed"
    if u < vp.p_allowed + vp.p_quarantined:
        return "Quarantined"
    return "Forbidden"


def quarantine_decision(rng: random.Random, vp: VerdictParams) -> str:
    return "Allowed" if rng.random() < vp.p_quarantine_allow_after_moderation else "Forbidden"


# -----------------------------
# Monitoring
# -----------------------------

class ResourceMonitor:
    """Periodic sampler of resource queue length and in-use count."""
    def __init__(self, env: simpy.Environment, name: str, res: simpy.Resource, interval_s: float):
        self.env = env
        self.name = name
        self.res = res
        self.interval_s = interval_s

        self.times: List[float] = []
        self.queue: List[int] = []
        self.in_use: List[int] = []

    def run(self):
        while True:
            self.times.append(self.env.now)
            self.queue.append(len(self.res.queue))
            self.in_use.append(len(self.res.users))
            yield self.env.timeout(self.interval_s)

    def mean_queue(self) -> float:
        return float(sum(self.queue) / len(self.queue)) if self.queue else 0.0

    def mean_utilization(self) -> float:
        if not self.in_use or self.res.capacity <= 0:
            return 0.0
        return float((sum(self.in_use) / len(self.in_use)) / self.res.capacity)


# -----------------------------
# Core simulation
# -----------------------------

def _use_resource(env: simpy.Environment, res: simpy.Resource, service_time_s: float):
    """
    Acquire a resource, wait, do service, release.
    Returns: (queue_wait_s, service_time_s)
    """
    t_req = env.now
    with res.request() as req:
        yield req
        q_wait = env.now - t_req
        yield env.timeout(service_time_s)
    return q_wait, service_time_s


class RequestRecord(dict):
    pass


class PlatformModel:
    def __init__(self, env: simpy.Environment, cfg: SimConfig):
        self.env = env
        self.cfg = cfg

        self.parser = simpy.Resource(env, capacity=cfg.parser_workers)
        self.dlp = simpy.Resource(env, capacity=cfg.dlp_workers)
        self.moderation = simpy.Resource(env, capacity=cfg.moderation_workers)
        self.llm = simpy.Resource(env, capacity=cfg.llm_requesters)

        self.monitors: Dict[str, ResourceMonitor] = {
            "parser": ResourceMonitor(env, "parser", self.parser, cfg.monitor_interval_s),
            "dlp": ResourceMonitor(env, "dlp", self.dlp, cfg.monitor_interval_s),
            "moderation": ResourceMonitor(env, "moderation", self.moderation, cfg.monitor_interval_s),
            "llm": ResourceMonitor(env, "llm", self.llm, cfg.monitor_interval_s),
        }
        for m in self.monitors.values():
            env.process(m.run())

        self._next_id = 1

        # throughput counters (after warmup)
        self.completed_total = 0
        self.completed_success = 0
        self.completed_forbidden = 0

    def next_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i


def process_request(env: simpy.Environment, model: PlatformModel, cfg: SimConfig, rng: random.Random, out: List[RequestRecord]):
    req_id = model.next_id()
    t0 = env.now
    has_file = rng.random() < cfg.p_has_file

    rec = RequestRecord(
        request_id=req_id,
        created_at_s=t0,
        has_file=has_file,
        verdict_initial=None,
        verdict_final=None,
        stage_wait_parser_s=0.0,
        stage_wait_dlp_s=0.0,
        stage_wait_moderation_s=0.0,
        stage_wait_llm_s=0.0,
        stage_service_parser_s=0.0,
        stage_service_prompt_s=0.0,
        stage_service_dlp_s=0.0,
        stage_service_moderation_s=0.0,
        stage_service_llm_ttft_s=0.0,
        stage_service_llm_gen_s=0.0,
        t_first_token_s=None,
        t_end_s=None,
        ttft_s=None,
        total_time_s=None,
        status=None,  # Completed / Forbidden
    )

    # Optional parsing for attachments
    if has_file:
        svc = sample_parse_time(rng, cfg.service)
        q_wait, _ = yield env.process(_use_resource(env, model.parser, svc))
        rec["stage_wait_parser_s"] = q_wait
        rec["stage_service_parser_s"] = svc

    # Prompt builder
    prompt_svc = sample_prompt_time(rng, cfg.service)
    rec["stage_service_prompt_s"] = prompt_svc
    yield env.timeout(prompt_svc)

    # DLP check
    dlp_svc = sample_dlp_time(rng, cfg.service, has_file)
    q_wait, _ = yield env.process(_use_resource(env, model.dlp, dlp_svc))
    rec["stage_wait_dlp_s"] = q_wait
    rec["stage_service_dlp_s"] = dlp_svc

    verdict = draw_verdict(rng, cfg.verdicts)
    rec["verdict_initial"] = verdict

    if verdict == "Forbidden":
        rec["verdict_final"] = "Forbidden"
        rec["status"] = "Forbidden"
        rec["t_end_s"] = env.now
        rec["total_time_s"] = rec["t_end_s"] - t0
        out.append(rec)

        if env.now >= cfg.warmup_s:
            model.completed_total += 1
            model.completed_forbidden += 1
        return

    if verdict == "Quarantined":
        mod_svc = sample_moderation_time(rng, cfg.service)
        q_wait, _ = yield env.process(_use_resource(env, model.moderation, mod_svc))
        rec["stage_wait_moderation_s"] = q_wait
        rec["stage_service_moderation_s"] = mod_svc

        verdict = quarantine_decision(rng, cfg.verdicts)
        rec["verdict_final"] = verdict
        if verdict == "Forbidden":
            rec["status"] = "Forbidden"
            rec["t_end_s"] = env.now
            rec["total_time_s"] = rec["t_end_s"] - t0
            out.append(rec)

            if env.now >= cfg.warmup_s:
                model.completed_total += 1
                model.completed_forbidden += 1
            return

    # Allowed path -> LLM-proxy/DMZ -> provider
    rec["verdict_final"] = "Allowed"

    t_llm_req = env.now
    with model.llm.request() as r:
        yield r
        rec["stage_wait_llm_s"] = env.now - t_llm_req

        llm_ttft_svc = sample_llm_ttft_service(rng, cfg.service)
        rec["stage_service_llm_ttft_s"] = llm_ttft_svc
        yield env.timeout(llm_ttft_svc)

        rec["t_first_token_s"] = env.now
        rec["ttft_s"] = rec["t_first_token_s"] - t0

        llm_gen_svc = sample_llm_gen_service(rng, cfg.service)
        rec["stage_service_llm_gen_s"] = llm_gen_svc
        yield env.timeout(llm_gen_svc)

    rec["status"] = "Completed"
    rec["t_end_s"] = env.now
    rec["total_time_s"] = rec["t_end_s"] - t0
    out.append(rec)

    if env.now >= cfg.warmup_s:
        model.completed_total += 1
        model.completed_success += 1


def source(env: simpy.Environment, model: PlatformModel, cfg: SimConfig, rng: random.Random, out: List[RequestRecord]):
    while True:
        lam = cfg.arrival.rate(env.now)
        if lam <= 0:
            yield env.timeout(1.0)
            continue
        dt = rng.expovariate(lam)
        yield env.timeout(dt)
        env.process(process_request(env, model, cfg, rng, out))


def run_simulation(cfg: SimConfig, seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    env = simpy.Environment()
    model = PlatformModel(env, cfg)

    records: List[RequestRecord] = []
    env.process(source(env, model, cfg, rng, records))
    env.run(until=cfg.sim_time_s)

    return {
        "records": records,
        "monitors": model.monitors,
        "completed_total": model.completed_total,
        "completed_success": model.completed_success,
        "completed_forbidden": model.completed_forbidden,
        "sim_time_s": cfg.sim_time_s,
        "warmup_s": cfg.warmup_s,
    }
