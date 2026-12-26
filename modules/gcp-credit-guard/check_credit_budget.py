#!/usr/bin/env python3
"""Does a GCP Billing Budget alert before your monthly developer credit is used up? (stdlib + gcloud, read-only)

  check_credit_budget.py --billing-account XXXXXX-XXXXXX-XXXXXX --tier pro|5x|20x

It inspects budget *rules* only. It does not know this month's spend, and a budget alerts, it does not stop billing.
"""
import argparse, json, os, shlex, subprocess, sys

CREDIT_USD = {"pro": 10, "5x": 40, "20x": 100}
NET_USD, NET_JPY = 1, 150


def amount(money):
    return int(money.get("units", 0)) + money.get("nanos", 0) / 1e9


def thresholds(tier, currency, fx_jpy_per_usd=150.0, threshold_amount=None):
    """(gross cap, near-zero net cap) in the billing account's currency."""
    if currency == "USD":
        return threshold_amount or CREDIT_USD[tier], NET_USD
    if currency == "JPY":
        return threshold_amount or CREDIT_USD[tier] * fx_jpy_per_usd, NET_JPY
    if threshold_amount is None:
        raise ValueError("--threshold-amount is required for currency " + currency)
    return threshold_amount, 1


def evaluate(budgets, tier, currency=None, fx_jpy_per_usd=150.0, threshold_amount=None):
    seen = [b.get("amount", {}).get("specifiedAmount", {}).get("currencyCode") for b in budgets]
    currency_assumed = currency is None and not any(seen)
    currency = currency or next((c for c in seen if c), "USD")
    gross_cap, net_cap = thresholds(tier, currency, fx_jpy_per_usd, threshold_amount)
    safe, trap, uncapped = [], [], []
    for budget in budgets:
        name = budget.get("displayName") or budget.get("name", "?")
        fixed = budget.get("amount", {}).get("specifiedAmount")
        if fixed is None:
            uncapped.append(name)  # lastPeriodAmount follows spend, so it is not a cap
            continue
        if fixed.get("currencyCode", currency) != currency or not budget.get("thresholdRules"):
            continue  # another currency, or a budget that never alerts
        value = amount(fixed)
        scope = budget.get("budgetFilter", {})
        if any(scope.get(k) for k in ("projects", "services", "labels", "subaccounts", "resourceAncestors")):
            continue  # covers only part of the account
        rule = budget.get("notificationsRule") or budget.get("allUpdatesRule") or {}
        if rule.get("disableDefaultIamRecipients") and not (
                rule.get("monitoringNotificationChannels") or rule.get("pubsubTopic")):
            continue  # alerts nobody
        treatment = scope.get("creditTypesTreatment", "INCLUDE_ALL_CREDITS")  # the API default
        alerts_in_time = min(r.get("thresholdPercent", 0) for r in budget["thresholdRules"]) <= 1.0
        if scope.get("calendarPeriod", "MONTH") != "MONTH" or "customPeriod" in scope or not alerts_in_time:
            continue
        if treatment == "EXCLUDE_ALL_CREDITS" and 0 < value <= gross_cap:
            safe.append(name)
        elif treatment == "INCLUDE_ALL_CREDITS":
            if 0 < value <= net_cap:
                safe.append(name)
            elif value >= gross_cap * 0.9:
                trap.append(name)  # alerts only after credit AND this much cash
    create = ("gcloud billing budgets create --billing-account=<BILLING_ACCOUNT_ID> --display-name=monthly-credit-guard "
              "--budget-amount=%d%s --credit-types-treatment=exclude-all-credits --calendar-period=month "
              "--threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0" % (gross_cap, currency))
    note = "budget rules only; budgets alert but do not stop spending"
    if currency_assumed:
        note += ("; no budget shows the account currency, so USD is assumed: for a non-USD account (for example JPY) "
                 "run again with --currency JPY (your currency) before running create_command")
    return {"has_safe_credit_guard": bool(safe), "safe_budgets": safe, "currency_code": currency,
            "recommended_gross_threshold": gross_cap, "double_spend_trap_budgets": trap,
            "uncapped_last_period_budgets": uncapped, "create_command": create,
            "note": note}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--billing-account", default=os.environ.get("GCP_BILLING_ACCOUNT_ID"))
    parser.add_argument("--tier", required=True, choices=sorted(CREDIT_USD))
    parser.add_argument("--currency", help="billing account currency (default: taken from the budgets, else USD)")
    parser.add_argument("--threshold-amount", type=float, help="gross cap in that currency")
    parser.add_argument("--fx-jpy-per-usd", type=float, default=150.0)
    args = parser.parse_args(argv)
    if not args.billing_account:
        parser.error("--billing-account or GCP_BILLING_ACCOUNT_ID is required")
    command = ["gcloud", "billing", "budgets", "list", "--billing-account=" + args.billing_account, "--format=json"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=120, check=True).stdout
        result = evaluate(json.loads(out or "[]"), args.tier, args.currency, args.fx_jpy_per_usd, args.threshold_amount)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        detail = getattr(e, "stderr", None) or str(e)
        print(json.dumps({"has_safe_credit_guard": False, "error": detail.strip()[:500],
                          "command": shlex.join(command)}), file=sys.stderr)
        return 1
    result["create_command"] = result["create_command"].replace("<BILLING_ACCOUNT_ID>", shlex.quote(args.billing_account))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["has_safe_credit_guard"] else 1


if __name__ == "__main__":
    sys.exit(main())
