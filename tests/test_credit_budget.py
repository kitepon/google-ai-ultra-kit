import unittest
import helpers  # noqa: F401
import check_credit_budget as guard


def budget(units, treatment=None, currency="USD", **extra):
    scope = {"calendarPeriod": "MONTH", **({"creditTypesTreatment": treatment} if treatment else {}), **extra}
    return {"displayName": "b", "budgetFilter": scope, "thresholdRules": [{"thresholdPercent": 0.9}],
            "amount": {"specifiedAmount": {"currencyCode": currency, "units": str(units)}}}


class Budget(unittest.TestCase):
    def test_gross_cap(self):
        self.assertTrue(guard.evaluate([budget(40, "EXCLUDE_ALL_CREDITS")], "5x")["has_safe_credit_guard"])
        self.assertFalse(guard.evaluate([budget(41, "EXCLUDE_ALL_CREDITS")], "5x")["has_safe_credit_guard"])

    def test_double_spend_trap(self):
        out = guard.evaluate([budget(100, "INCLUDE_ALL_CREDITS"), budget(100)], "20x")
        self.assertFalse(out["has_safe_credit_guard"])
        self.assertEqual(len(out["double_spend_trap_budgets"]), 2)
        self.assertIn("exclude-all-credits", out["create_command"])

    def test_near_zero_net_and_jpy(self):
        self.assertTrue(guard.evaluate([budget(150, currency="JPY")], "5x")["has_safe_credit_guard"])
        out = guard.evaluate([budget(6000, "EXCLUDE_ALL_CREDITS", "JPY")], "5x")
        self.assertTrue(out["has_safe_credit_guard"])
        self.assertEqual(out["currency_code"], "JPY")

    def test_pro_tier(self):
        self.assertTrue(guard.evaluate([budget(10, "EXCLUDE_ALL_CREDITS")], "pro")["has_safe_credit_guard"])
        out = guard.evaluate([budget(10, "INCLUDE_ALL_CREDITS")], "pro")
        self.assertFalse(out["has_safe_credit_guard"])
        self.assertEqual(out["double_spend_trap_budgets"], ["b"])

    def test_not_a_cap(self):
        last = {"displayName": "l", "amount": {"lastPeriodAmount": {}}, "thresholdRules": [{"thresholdPercent": 1}]}
        scoped = budget(1, projects=["projects/1"])
        silent = {**budget(1), "thresholdRules": []}
        out = guard.evaluate([last, scoped, silent], "5x")
        self.assertFalse(out["has_safe_credit_guard"])
        self.assertEqual(out["uncapped_last_period_budgets"], ["l"])

    def test_folder_scope_and_silent_budgets(self):
        folder = budget(40, "EXCLUDE_ALL_CREDITS", resourceAncestors=["folders/1"])
        silent = [{**budget(40, "EXCLUDE_ALL_CREDITS"), key: {"disableDefaultIamRecipients": True}}
                  for key in ("notificationsRule", "allUpdatesRule")]
        self.assertFalse(guard.evaluate([folder, *silent], "5x")["has_safe_credit_guard"])
        for extra in ({"pubsubTopic": "projects/p/topics/t"}, {"monitoringNotificationChannels": ["c"]}):
            heard = {**budget(40, "EXCLUDE_ALL_CREDITS"), "notificationsRule": {"disableDefaultIamRecipients": True, **extra}}
            self.assertTrue(guard.evaluate([heard], "5x")["has_safe_credit_guard"])

    def test_assumed_currency_is_called_out(self):
        self.assertIn("--currency JPY", guard.evaluate([], "5x")["note"])
        self.assertNotIn("--currency", guard.evaluate([], "5x", "JPY")["note"])
        self.assertNotIn("--currency", guard.evaluate([budget(40)], "5x")["note"])


if __name__ == "__main__":
    unittest.main()
