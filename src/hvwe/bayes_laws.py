import math
from dataclasses import dataclass

@dataclass(slots=True)
class HypothesisEvidence:
    """
    Байесовский счётчик гипотезы (Beta-апостериор + SPRT Вальда):
    - alpha, beta: псевдосчётчики Beta(alpha, beta).
    - llr: логарифм отношения правдоподобий SPRT (H1: p1=0.75 против H0: p0=0.15).
    - opportunity_misses: число случаев, когда УСЛОВИЯ гипотезы наступили, но исход не подтвердился.
      Затухание идёт строго по opportunity_misses, а не по времени (редкие верные законы не умирают!).
    """
    alpha: float = 1.0
    beta: float = 1.0
    llr: float = 0.0
    opportunity_misses: int = 0
    confirmations: int = 0

    P1: float = 0.75   # целевая частота истинного закона
    P0: float = 0.15   # фоновая частота случайного шума
    SPRT_UPPER: float = 2.20   # ~ ln((1 - 0.10) / 0.10) -> переход в status=2
    SPRT_LOWER: float = -1.60  # -> развенчание (status=0 / DEBUNKED)

    @property
    def posterior_mean(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    @property
    def lower_ci_95(self) -> float:
        """Нижняя 95% доверительная граница (приближение Вильсона/нормальное для Beta)."""
        n = self.alpha + self.beta
        p = self.posterior_mean
        std = math.sqrt(max(1e-6, p * (1.0 - p) / (n + 1.0)))
        return max(0.0, p - 1.65 * std)

    def observe_support(self, weight: float = 1.0) -> str:
        """Подтверждение в реальном мире, взвешенное по достоверности сенсора weight in (0..1]."""
        w = max(0.05, min(1.0, float(weight)))
        self.alpha += w
        self.confirmations += 1
        self.llr += w * math.log(self.P1 / self.P0)
        if self.llr >= self.SPRT_UPPER and self.lower_ci_95 > self.P0:
            return "CONFIRMED"
        return "QUARANTINE"

    def observe_opportunity_miss(self, weight: float = 1.0) -> str:
        """
        Условия гипотезы наступили, но ожидаемый эффект НЕ произошёл.
        Опровержение взвешивается по уверенности сенсора weight (один слепой глюк в тумане не убьёт закон!).
        """
        w = max(0.05, min(1.0, float(weight)))
        self.beta += w
        self.opportunity_misses += 1
        self.llr += w * math.log((1.0 - self.P1) / (1.0 - self.P0))
        if self.llr <= self.SPRT_LOWER or self.posterior_mean < 0.25:
            return "DEBUNKED"
        if self.llr < self.SPRT_UPPER * 0.5:
            return "DEMOTE_TO_QUARANTINE"
        return "KEEP_STATUS"
