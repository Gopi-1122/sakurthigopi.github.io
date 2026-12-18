"""Unit tests for EcoSave AI core logic. Run: python3 -m unittest discover tests
(or pytest). No web framework required."""
import os
import sys
import unittest
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.core import (Charity, FoodItem, analytics_overview, detect_surplus,
                          match_charities, predict_demand, recommendations,
                          safety_eligibility, waste_risk_score)

TODAY = date(2026, 12, 18)
TOMORROW = (TODAY + timedelta(days=1)).isoformat()
YESTERDAY = (TODAY - timedelta(days=1)).isoformat()


class TestForecast(unittest.TestCase):
    def test_weekend_higher_than_monday(self):
        mon = predict_demand("bakery", 0)["predicted_demand"]
        sat = predict_demand("bakery", 5)["predicted_demand"]
        self.assertGreater(sat, mon)

    def test_promotion_increases_demand(self):
        plain = predict_demand("sandwiches", 2, promotion=False)["predicted_demand"]
        promo = predict_demand("sandwiches", 2, promotion=True)["predicted_demand"]
        self.assertGreater(promo, plain)

    def test_prediction_non_negative_with_interval(self):
        r = predict_demand("dairy", 6, is_holiday=True)
        self.assertGreaterEqual(r["predicted_demand"], 0)
        self.assertLessEqual(r["confidence_interval"][0], r["predicted_demand"])
        self.assertGreaterEqual(r["confidence_interval"][1], r["predicted_demand"])


class TestFoodSafety(unittest.TestCase):
    def test_past_use_by_never_eligible(self):
        item = FoodItem("Chicken Sandwich", "sandwiches", 45, use_by=YESTERDAY, storage="chilled")
        self.assertFalse(safety_eligibility(item, TODAY)["eligible"])

    def test_within_use_by_eligible(self):
        item = FoodItem("Chicken Sandwich", "sandwiches", 45, use_by=TOMORROW, storage="chilled")
        self.assertTrue(safety_eligibility(item, TODAY)["eligible"])

    def test_past_best_before_still_eligible_with_labelling(self):
        item = FoodItem("Croissants", "bakery", 30, best_before=YESTERDAY, use_by=TOMORROW)
        result = safety_eligibility(item, TODAY)
        self.assertTrue(result["eligible"])
        self.assertIn("best-before", result["reasons"][0])

    def test_broken_cold_chain_blocked(self):
        item = FoodItem("Milk", "dairy", 20, use_by=TOMORROW, storage="chilled", storage_ok=False)
        self.assertFalse(safety_eligibility(item, TODAY)["eligible"])

    def test_undeclared_allergens_blocked(self):
        item = FoodItem("Sandwich", "sandwiches", 10, use_by=TOMORROW,
                        allergens=["peanuts"], allergens_declared=False)
        self.assertFalse(safety_eligibility(item, TODAY)["eligible"])


class TestSurplus(unittest.TestCase):
    def test_surplus_calculation(self):
        item = FoodItem("Sandwiches", "sandwiches", 120, use_by=TOMORROW,
                        storage="chilled", unit_price_gbp=3.20)
        r = detect_surplus(item, predicted_demand=75, today=TODAY)
        self.assertEqual(r["potential_surplus"], 45)
        self.assertTrue(r["donation_eligible"])
        self.assertAlmostEqual(r["estimated_value_at_risk_gbp"], 144.0)

    def test_no_surplus_no_actions(self):
        item = FoodItem("Milk", "dairy", 50, use_by=TOMORROW, storage="chilled")
        r = detect_surplus(item, predicted_demand=80, today=TODAY)
        self.assertEqual(r["potential_surplus"], 0)
        self.assertEqual(r["recommended_actions"], [])

    def test_unsafe_surplus_recommends_disposal_not_donation(self):
        item = FoodItem("Sandwiches", "sandwiches", 120, use_by=YESTERDAY, storage="chilled")
        r = detect_surplus(item, predicted_demand=75, today=TODAY)
        self.assertFalse(r["donation_eligible"])
        self.assertTrue(any("Do NOT donate" in a for a in r["recommended_actions"]))


class TestMatching(unittest.TestCase):
    def setUp(self):
        self.charities = [
            Charity("Near Food Bank", ["sandwiches", "bakery"], 300, 2.0, True, ["ambient", "chilled"]),
            Charity("Far Kitchen", ["ready_meals"], 50, 25.0, False, ["ambient"]),
        ]

    def test_best_match_ranked_first_with_explanation(self):
        item = FoodItem("Chicken Sandwich", "sandwiches", 45, use_by=TOMORROW, storage="chilled")
        ranked = match_charities(item, self.charities, TODAY)
        self.assertEqual(ranked[0]["charity"], "Near Food Bank")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        self.assertIn("needs sandwiches", ranked[0]["explanation"])

    def test_unsafe_food_matches_nobody(self):
        item = FoodItem("Chicken Sandwich", "sandwiches", 45, use_by=YESTERDAY, storage="chilled")
        ranked = match_charities(item, self.charities, TODAY)
        self.assertEqual(len(ranked), 1)
        self.assertIsNone(ranked[0]["charity"])
        self.assertFalse(ranked[0]["eligible"])

    def test_allergen_restriction_blocks(self):
        charities = [Charity("Nut-Free Pantry", ["bakery"], 100, 1.0, True,
                             ["ambient"], allergen_restrictions=["peanuts"])]
        item = FoodItem("Peanut Flapjack", "bakery", 20, best_before=TOMORROW,
                        allergens=["peanuts"], allergens_declared=True)
        ranked = match_charities(item, charities, TODAY)
        self.assertEqual(ranked[0]["score"], 0)
        self.assertIn("BLOCKED", ranked[0]["explanation"])


class TestRecommendationsAndAnalytics(unittest.TestCase):
    def test_recommendations_prioritise_safety(self):
        unsafe = detect_surplus(FoodItem("Sandwiches", "sandwiches", 120, use_by=YESTERDAY,
                                         storage="chilled"), 75, TODAY)
        safe = detect_surplus(FoodItem("Croissants", "bakery", 90, best_before=TOMORROW,
                                       unit_price_gbp=1.85), 55, TODAY)
        recs = recommendations([safe, unsafe])
        self.assertTrue(any("Do not redistribute" in r["action"] for r in recs))
        self.assertEqual(recs[0]["priority"], "high")

    def test_analytics_definitions_present(self):
        r = detect_surplus(FoodItem("Sandwiches", "sandwiches", 120, use_by=TOMORROW,
                                    storage="chilled", unit_price_gbp=3.2), 75, TODAY)
        overview = analytics_overview([r], donations_completed=3)
        self.assertEqual(overview["predicted_surplus_units"], 45)
        self.assertIn("definitions", overview)

    def test_waste_risk_levels(self):
        self.assertEqual(waste_risk_score(120, 60, 1)["level"], "high")
        self.assertEqual(waste_risk_score(100, 98, 7)["level"], "low")


if __name__ == "__main__":
    unittest.main()
