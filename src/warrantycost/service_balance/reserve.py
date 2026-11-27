"""每张已受理保修单的待付留款。

留款只补齐「系列模型预测（含留出样本低估幅度）」相对「已核准入账」的差额，
核准款只抵本单；完工且对账无暂挂才撤下预测。缺少留出样本或工况超出历史时
转待核，不把未知负债显示成零元。
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from .contracts import RecordError, label, magnitude


@dataclass(frozen=True, slots=True)
class CompletionRecord:
    """已入档的完工记录。

    ``closed`` 是实际完工序号日，``filed`` 是记录入档（发布）日。只有二者都
    已到决策日，完工才算确认；晚到的记录入档前仍按未完工处理。
    """

    claim: str
    closed: int
    filed: int

    @classmethod
    def parse(cls, document: Mapping) -> "CompletionRecord":
        if not isinstance(document, Mapping):
            raise RecordError("document", "OBJECT_REQUIRED")
        claim = label(document, "claim", max_chars=38)
        closed = magnitude(document, "closed", 1, 365, whole=True)
        filed = magnitude(document, "filed", 1, 365, whole=True)
        return cls(claim=claim, closed=closed, filed=filed)

    def evidence(self) -> dict:
        return {"claim": self.claim, "closed": self.closed, "filed": self.filed}


def visible_completions(documents, *, decision_day):
    """返回 ``claim -> 是否已确认完工`` 与解析异常。

    同一保修单出现多个版本时以最近入档的版本为准；只有 ``max(closed, filed)``
    不晚于决策日才算确认完工，晚到记录不会提前撤下预测。
    """
    latest = {}
    exceptions = []
    for row, raw in enumerate(documents, start=1):
        if raw is None:
            exceptions.append({"源行": row, "原因": "不是完工对象"})
            continue
        try:
            record = CompletionRecord.parse(raw)
        except RecordError as issue:
            exceptions.append({"源行": row, "字段": issue.field, "异常": issue.reason})
            continue
        prior = latest.get(record.claim)
        if prior is None or (record.filed, record.closed) > (prior.filed, prior.closed):
            latest[record.claim] = record
    confirmed = {
        claim: max(record.closed, record.filed) <= decision_day
        for claim, record in latest.items()
    }
    return confirmed, exceptions


@dataclass(frozen=True, slots=True)
class ReserveLine:
    claim: str
    seller: str
    projected: int | None
    booked: int
    frozen: int
    reserve: int | None
    state: str

    def evidence(self) -> dict:
        return {
            "保修单": self.claim,
            "服务商": self.seller,
            "成本预测（分）": self.projected,
            "核准入账（分）": self.booked,
            "暂挂（分）": self.frozen,
            "待留款（分）": self.reserve,
            "留款处理": self.state,
        }


def reserve_amount(*, projected, distance, support, booked, frozen, completed, reconciled, distance_limit):
    """单张保修单的待留款与处理。

    ``projected`` 已包含留出样本的低估幅度。返回 ``(金额, 处理)``；金额为
    ``None`` 表示无法估算且暂无已知挂账，不得当作零元。
    """
    if completed and reconciled and frozen == 0:
        # 完工且对账确无暂挂，预测撤下，不再占款。
        return 0, "已完工结清撤预测"

    trustworthy = (
        projected is not None
        and support is not None
        and support > 0
        and distance is not None
        and distance <= distance_limit
    )
    if not trustworthy:
        # 缺少留出样本或工况超出训练范围：仍欠款的转待核，不能显示成零元。
        if frozen > 0:
            return frozen, "转待核"
        return None, "转待核"

    # 只补齐预测里尚未入账的差额，已入账部分不再重复占款；
    # 实际暂挂比预测差额大时以暂挂为准。
    amount = max(projected - booked, frozen, 0)
    if amount == 0:
        return 0, "核准已抵预测"
    if completed and frozen > 0:
        # 完工但还有暂挂款，继续留款直至对清。
        return amount, "已完工继续留款"
    if completed:
        # 完工但尚未对账，不能当作对账无暂挂而撤下预测。
        return amount, "已完工待对账继续留款"
    if frozen > 0:
        return amount, "暂挂继续留款"
    return amount, "按预测留款"


def plan_reserves(claims, forecasts, statements, completions, *, distance_limit):
    """为每张已受理保修单计算待留款。

    ``claims`` 是 ``(claim, seller)`` 序列，``forecasts`` 为
    ``claim -> {projected, distance, support}``，``statements`` 为对账结果。
    核准款只抵本单：超出本单预测的部分不会冲减其他保修单。
    """
    money = defaultdict(lambda: [0, 0])
    touched = set()
    for row in statements:
        cell = money[row["claim"]]
        touched.add(row["claim"])
        if row["reason"] == "核对通过":
            cell[0] += row["invoice_cents"]
        else:
            cell[1] += row["invoice_cents"]

    lines = []
    for claim, seller in claims:
        booked, frozen = money.get(claim, [0, 0])
        info = forecasts.get(claim) or {}
        amount, state = reserve_amount(
            projected=info.get("projected"),
            distance=info.get("distance"),
            support=info.get("support"),
            booked=booked,
            frozen=frozen,
            completed=bool(completions.get(claim, False)),
            reconciled=claim in touched,
            distance_limit=distance_limit,
        )
        lines.append(ReserveLine(claim, seller, info.get("projected"), booked, frozen, amount, state))
    return lines


def reserve_totals(lines):
    known = sum(line.reserve for line in lines if line.reserve is not None)
    return {
        "reserve_cents": known,
        "pending": sum(line.state == "转待核" for line in lines),
        "unknown": sum(line.reserve is None for line in lines),
    }
