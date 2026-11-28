
import unittest
from predict import predict


class TestResumePrediction(unittest.TestCase):

    def setUp(self):
        self.resume = """
        B.E. Computer Science
        Skills: Python, Java, SQL, Flask.
        2 years of experience in software development.
        """

        self.job = """
        Software Developer
        Required skills: Python, Java, SQL, React, AWS.
        Minimum 3 years of experience.
        Bachelor degree required.
        """

    def test_valid_prediction(self):
        result = predict(self.resume, self.job)

        self.assertIn("score", result)
        self.assertIn("category", result)
        self.assertIn("matched_skills", result)
        self.assertIn("missing_mandatory_requirements", result)

        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)

        self.assertIn(
            result["category"],
            ["Suitable", "Partially Suitable", "Unsuitable"]
        )

    def test_empty_resume(self):
        with self.assertRaises(ValueError):
            predict("", self.job)

    def test_empty_job_description(self):
        with self.assertRaises(ValueError):
            predict(self.resume, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
