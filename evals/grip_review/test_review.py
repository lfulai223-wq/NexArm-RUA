import unittest

from review import assess, review, window


class TestGripReview(unittest.TestCase):
    def test_material_alone_is_insufficient(self):
        self.assertEqual(review(dict(material="plastic", contents="solid", stable=True)), "check_structure")

    def test_same_material_different_structure(self):
        case = dict(material="metal", contents="empty", stable=True)
        self.assertNotEqual(review(dict(case, structure="rigid")), review(dict(case, structure="thin_wall")))

    def test_liquid_no_transfer(self):
        self.assertEqual(review(dict(structure="thin_wall", contents="liquid", stable=True,
                                     same_pose_reference=True)), "empty_sample_first")

    def test_no_valid_contour(self):
        self.assertEqual(review(dict(stable=False, same_pose_reference=True)), "recheck_contour")

    def test_too_thin(self):
        self.assertEqual(window([3, 4], [5, 50], [0, 1], 0)["status"], "check_gripper_range")

    def test_uncertainty_exhausts_margin(self):
        self.assertEqual(window([20, 22], [5, 50], [1, 4], 0.5)["status"], "no_margin")

    def test_geometry_only(self):
        self.assertEqual(window([20, 21], [5, 50], [1, 4], 0.5)["gap_interval_mm"], [17.5, 18.5])

    def test_no_invented_measurements(self):
        self.assertEqual(window(None, [5, 50], [1, 4], 0)["status"], "missing_calibration")
        for v in (-1, float("nan"), True):
            self.assertEqual(window([20, 21], [5, 50], [1, 4], v)["status"], "invalid_input")

    def test_unstable_pose_defers_geometry(self):
        self.assertEqual(assess(dict(stable=False))["geometry"]["status"], "deferred")

    def test_case_uses_measured_size(self):
        case = dict(stable=True, structure="rigid", contents="solid", gap_mm=[5, 50],
                    compression_mm=[0, 1], error_mm=0.1)
        self.assertEqual(assess(dict(case, width_mm=[3, 4]))["geometry"]["status"], "check_gripper_range")
        self.assertEqual(assess(dict(case, width_mm=[20, 20.1]))["geometry"]["status"], "geometry_only")

    def test_bottles_share_review_not_settings(self):
        import json
        from review import HERE
        cases = json.loads((HERE / "cases.json").read_text())
        for name in ("眼药水瓶 N01", "爽肤水瓶"):
            result = assess(cases[name])
            self.assertEqual(result["family"], "plastic_bottle")
            self.assertEqual(result["review"], "review_bottle_deformation")
            self.assertFalse(result["transfer_grip_settings"])
            self.assertEqual(result["geometry"]["status"], "deferred")
            self.assertEqual(result["deformation"]["status"], "unmatched_views")

    def test_unconfirmed_seal(self):
        self.assertEqual(review(dict(family="plastic_bottle", stable=True, contents="liquid")), "check_seal")

    def test_width_changes(self):
        from review import deformation
        for held, released, expected in [(90, 100, "apparent_narrowing"), (90, 95, "review_residual"),
                                         (99, 100, "unresolved"), (110, 100, "review_widening")]:
            self.assertEqual(deformation(100, held, released, comparable=True, uncertainty=2)["status"], expected)
        self.assertEqual(deformation(100, 90, 100, comparable=False, uncertainty=2)["status"], "unmatched_views")
