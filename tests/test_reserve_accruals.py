from dataclasses import replace

import pytest

from warrantycost.pipeline import run
from warrantycost.service_balance.contracts import InvoiceNote
from warrantycost.service_balance.reserve import (
    CompletionRecord, plan_reserves, reserve_amount, reserve_totals, visible_completions,
)
from warrantycost.service_balance.service import reconcile


def note(key, claim, *, units=0, part="X-5", labor=1000, part_cents=0, tax=100, delta=0):
    return InvoiceNote.parse(dict(line=key,claim=claim,part=part,units=units,labor_cents=labor,
                                   part_cents=part_cents,tax_cents=tax,invoice_cents=labor+part_cents+tax+delta))


def forecast(cents, *, distance=1.0, support=8):
    return {"projected":cents,"distance":distance,"support":support}


def reserves_for(claims, forecasts, statements, completions=(), *, distance_limit=6.5):
    return plan_reserves(claims,forecasts,statements,dict(completions),distance_limit=distance_limit)


# --- 单张留款口径 ---------------------------------------------------------

def test_partial_booking_reserves_only_unbooked_remainder():
    # 先入账时不按整单重复占款：预测 10 000，已入账 6 000，只留 4 000。
    amount,state=reserve_amount(projected=10000,distance=1,support=8,booked=6000,frozen=0,
                                completed=False,reconciled=True,distance_limit=6.5)
    assert amount==4000 and state=="按预测留款"


def test_each_claim_reserves_independently_and_never_credits_others():
    statements=[{"claim":"A","reason":"核对通过","invoice_cents":20000},
                {"claim":"B","reason":"核对通过","invoice_cents":100}]
    lines=reserves_for([("A","甲"),("B","乙")],{"A":forecast(15000),"B":forecast(9000)},statements)
    by={line.claim:line for line in lines}
    # A 已入账超过本单估算，不产生负留款，也不去冲减 B。
    assert by["A"].reserve==0 and by["A"].state=="核准已抵预测"
    assert by["B"].reserve==8900


def test_known_hold_larger_than_forecast_remainder_is_still_reserved():
    line,=reserves_for([("A","甲")],{"A":forecast(3000)},
                       [{"claim":"A","reason":"备件超出授权","invoice_cents":5000}])
    assert line.frozen==5000 and line.reserve==5000 and line.state=="暂挂继续留款"


# --- 完工撤预测 -----------------------------------------------------------

def test_completion_only_withdraws_forecast_when_no_hold_remains():
    books=[{"claim":"A","reason":"核对通过","invoice_cents":4000}]
    cleared=reserves_for([("A","甲")],{"A":forecast(9000)},books,{"A":True})
    held=reserves_for([("A","甲")],{"A":forecast(9000)},
                      books+[{"claim":"A","reason":"金额组成不符","invoice_cents":1200}],{"A":True})
    assert cleared[0].reserve==0 and cleared[0].state=="已完工结清撤预测"
    # 完工但还有暂挂款，继续留款，预测不清零。
    assert held[0].reserve==max(9000-4000,1200) and held[0].state=="已完工继续留款"


def test_completion_without_reconciliation_cannot_withdraw_forecast():
    # 完工但还没有任何结算行，未经对账不能算「对账无暂挂」。
    line,=reserves_for([("A","甲")],{"A":forecast(6000)},{},{"A":True})
    assert line.reserve==6000 and line.state=="已完工待对账继续留款"


def test_incomplete_claim_keeps_forecast_reserve_even_without_holds():
    line,=reserves_for([("A","甲")],{"A":forecast(7000)},[],{"A":False})
    assert line.reserve==7000 and line.state=="按预测留款"


# --- 缺少样本 / 分布外转待核 ---------------------------------------------

def test_missing_holdout_sample_turns_pending_never_zero():
    # 无预测（缺留出样本）但有欠款：转待核并按已知暂挂留款。
    line,=reserves_for([("A","甲")],{},
                       [{"claim":"A","reason":"保修单未受理","invoice_cents":3300}])
    assert line.projected is None
    assert line.reserve==3300 and line.state=="转待核"
    # 无预测又无欠款：不得显示成零元。
    blank,=reserves_for([("B","乙")],{},[])
    assert blank.reserve is None and blank.state=="转待核"


def test_out_of_range_workload_turns_pending_not_auto_reserved():
    line,=reserves_for([("A","甲")],{"A":forecast(8000,distance=9.9)},
                       [{"claim":"A","reason":"金额组成不符","invoice_cents":700}])
    assert line.reserve==700 and line.state=="转待核"


def test_reserve_totals_separate_known_unknown_and_pending():
    statements=[{"claim":"E","reason":"保修单未受理","invoice_cents":2000}]
    lines=reserves_for([("A","甲"),("B","乙"),("E","戊")],
                       {"A":forecast(5000)},statements,{"A":False,"B":False,"E":False})
    report=reserve_totals(lines)
    assert report["reserve_cents"]==5000+2000  # 已知预测 + 待核已知暂挂
    assert report["pending"]==2               # B、E 转待核
    assert report["unknown"]==1               # B 无金额（None），E 有金额


# --- 完工记录入档 ---------------------------------------------------------

def test_late_completion_is_not_confirmed_before_it_is_filed():
    notices=[{"claim":"A","closed":40,"filed":60},{"claim":"B","closed":50,"filed":50}]
    confirmed,issues=visible_completions(notices,decision_day=55)
    assert confirmed=={"A":False,"B":True}
    assert not issues


def test_latest_filed_completion_version_wins_and_bad_rows_are_isolated():
    notices=[{"claim":"A","closed":40,"filed":50},{"claim":"A","closed":45,"filed":52},
             {"claim":"B","closed":40},{"claim":"C","filed":40}]
    confirmed,issues=visible_completions(notices,decision_day=55)
    assert confirmed["A"] is True
    assert {row["字段"] for row in issues}=={"closed","filed"}
    assert len(issues)==2


def test_completion_contract_round_trip_and_validation():
    entry=CompletionRecord.parse({"claim":"A","closed":3,"filed":4})
    assert CompletionRecord.parse(entry.evidence())==entry
    with pytest.raises(ValueError,match="closed:NUMBER_RANGE"):
        CompletionRecord.parse({"claim":"A","closed":0,"filed":4})


# --- 运行时快照 -----------------------------------------------------------

@pytest.mark.parametrize("limit",[1,4,18,45])
def test_runtime_reports_reserve_and_pending_without_zero_masking(limit):
    result=run(limit)
    lines={row["保修单"]:row for row in result["reserve_lines"]}
    assert lines
    # 缺样本的受理单既不是零元，也不因未知预测被清零。
    for row in lines.values():
        if row["成本预测（分）"] is None:
            assert row["留款处理"]=="转待核"
            assert row["待留款（分）"] is None or row["待留款（分）"]>0
    # 完工且无暂挂的单撤下预测。
    cleared=[row for row in lines.values() if row["留款处理"]=="已完工结清撤预测"]
    assert cleared and all(row["暂挂（分）"]==0 and row["待留款（分）"]==0 for row in cleared)
    assert result["metrics"]["待核留款单"]==sum(row["留款处理"]=="转待核" for row in lines.values())
    assert result["metrics"]["待留款（元）"]>=0


def test_runtime_late_completion_keeps_reserve_until_filed():
    result=run(3)
    late={row["保修单"]:row for row in result["reserve_lines"]}["CS-087-004"]
    # closed=80 但 filed=90 晚于决策日 87：照常留款，未撤预测。
    assert late["留款处理"]=="暂挂继续留款" and late["待留款（分）"]>0
