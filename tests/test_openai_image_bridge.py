import unittest

from openai_image_bridge import images_response


class ImagesResponseTextResults(unittest.TestCase):
    def test_text_and_json_results_stay_out_of_data(self):
        view = {"job_id": "j", "results": [
            {"n": 0, "mime": "image/png", "url": "/v1/jobs/j/result/0"},
            {"n": 1, "mime": "text/plain", "url": "/v1/jobs/j/result/1"},
            {"n": 2, "mime": "application/json", "url": "/v1/jobs/j/result/2"},
            {"n": 3, "mime": "video/mp4", "url": "/v1/jobs/j/result/3"},
        ]}
        data = images_response(view, "url")["data"]
        self.assertEqual([d["url"] for d in data], ["/v1/jobs/j/result/0", "/v1/jobs/j/result/3"])
        self.assertEqual([d["mime"] for d in data], ["image/png", "video/mp4"])

    def test_missing_mime_is_kept(self):
        view = {"job_id": "j", "results": [{"n": 0, "url": "/v1/jobs/j/result/0"}]}
        self.assertEqual(len(images_response(view, "url")["data"]), 1)


if __name__ == "__main__":
    unittest.main()
