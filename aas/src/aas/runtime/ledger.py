"""Multi-resource Ledger tracking committed, reserved, and remaining budgets."""
from __future__ import annotations
from pydantic import BaseModel, Field, ConfigDict


class ResourceVector(BaseModel):
    cost: float = Field(default=0.0, ge=0.0)
    tokens: int = Field(default=0, ge=0)
    risk: float = Field(default=0.0, ge=0.0)

    model_config = ConfigDict(frozen=True)


class ResourceLedger:
    """Authoritative resource ledger enforcing conservation invariants across plan generations."""

    def __init__(self, total_cost: float, total_tokens: int, total_risk: float):
        self.total_cost = total_cost
        self.total_tokens = total_tokens
        self.total_risk = total_risk

        self.cost_rem = total_cost
        self.cost_resv = 0.0
        self.cost_commit = 0.0

        self.tokens_rem = total_tokens
        self.tokens_resv = 0
        self.tokens_commit = 0

        self.risk_rem = total_risk
        self.risk_resv = 0.0
        self.risk_commit = 0.0

        self.assert_invariants()

    def assert_invariants(self) -> None:
        """Verify that rem + resv + commit == total for all resource dimensions."""
        if self.total_cost < float("inf"):
            assert abs((self.cost_rem + self.cost_resv + self.cost_commit) - self.total_cost) < 1e-6, (
                f"Cost ledger invariant violated: rem={self.cost_rem}, resv={self.cost_resv}, "
                f"commit={self.cost_commit}, total={self.total_cost}"
            )
        assert (self.tokens_rem + self.tokens_resv + self.tokens_commit) == self.total_tokens, (
            f"Token ledger invariant violated: rem={self.tokens_rem}, resv={self.tokens_resv}, "
            f"commit={self.tokens_commit}, total={self.total_tokens}"
        )
        if self.total_risk < float("inf"):
            assert abs((self.risk_rem + self.risk_resv + self.risk_commit) - self.total_risk) < 1e-6, (
                f"Risk ledger invariant violated: rem={self.risk_rem}, resv={self.risk_resv}, "
                f"commit={self.risk_commit}, total={self.total_risk}"
            )

    def can_reserve(self, cost: float, tokens: int, risk: float) -> bool:
        return (
            (cost <= self.cost_rem + 1e-9) and
            (tokens <= self.tokens_rem) and
            (risk <= self.risk_rem + 1e-9)
        )

    def reserve(self, cost: float, tokens: int, risk: float) -> bool:
        if not self.can_reserve(cost, tokens, risk):
            return False
        self.cost_rem -= cost
        self.cost_resv += cost

        self.tokens_rem -= tokens
        self.tokens_resv += tokens

        self.risk_rem -= risk
        self.risk_resv += risk

        self.assert_invariants()
        return True

    def commit(self, cost: float, tokens: int, risk: float) -> None:
        assert cost <= self.cost_resv + 1e-9, f"Cannot commit cost {cost} > reserved {self.cost_resv}"
        assert tokens <= self.tokens_resv, f"Cannot commit tokens {tokens} > reserved {self.tokens_resv}"
        assert risk <= self.risk_resv + 1e-9, f"Cannot commit risk {risk} > reserved {self.risk_resv}"

        self.cost_resv -= cost
        self.cost_commit += cost

        self.tokens_resv -= tokens
        self.tokens_commit += tokens

        self.risk_resv -= risk
        self.risk_commit += risk

        self.assert_invariants()

    def refund(self, cost: float, tokens: int, risk: float) -> None:
        """Refund unlaunched reserved budget back to remaining pool."""
        assert cost <= self.cost_resv + 1e-9, f"Cannot refund cost {cost} > reserved {self.cost_resv}"
        assert tokens <= self.tokens_resv, f"Cannot refund tokens {tokens} > reserved {self.tokens_resv}"
        assert risk <= self.risk_resv + 1e-9, f"Cannot refund risk {risk} > reserved {self.risk_resv}"

        self.cost_resv -= cost
        self.cost_rem += cost

        self.tokens_resv -= tokens
        self.tokens_rem += tokens

        self.risk_resv -= risk
        self.risk_rem += risk

        self.assert_invariants()
