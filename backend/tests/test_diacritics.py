import unittest

from backend.app.services.diacritics import DiacriticRestorer, PromptReader, fold, looks_unaccented_vietnamese


class FakeRestorer:
    ANSWERS = {
        "nguoi dan ong di xe dap": ["người đàn ông đi xe đạp"],
        "mua lan": ["múa lân", "mưa lan"],
    }

    def restore(self, text, count=1):
        return self.ANSWERS.get(text, [])[:count]


class BrokenRestorer:
    def restore(self, text, count=1):
        raise OSError("weights not found")


class DetectionTests(unittest.TestCase):
    def test_finds_unaccented_vietnamese(self):
        for text in ("nguoi dan ong di xe dap", "mua lan", "lu lut o chau A", "Xe tang tren duong pho"):
            self.assertTrue(looks_unaccented_vietnamese(text), text)

    def test_leaves_english_alone(self):
        for text in ("a man in a hat", "two men on a boat", "lion dance on poles", "a cat on a mat", "2024", ""):
            self.assertFalse(looks_unaccented_vietnamese(text), text)

    def test_accented_vietnamese_needs_nothing(self):
        self.assertFalse(looks_unaccented_vietnamese("người đàn ông đi xe đạp"))

    def test_fold(self):
        self.assertEqual(fold("Đèn ĐỎ ở Huế"), "den do o hue")


class PromptReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = PromptReader(FakeRestorer())

    def test_long_prompt_is_restored(self):
        reading = self.reader.read("nguoi dan ong di xe dap")
        self.assertEqual((reading.text, reading.restored), ("người đàn ông đi xe đạp", True))

    def test_short_prompt_only_gets_suggestions(self):
        reading = self.reader.read("mua lan")
        self.assertEqual((reading.text, reading.restored, reading.suggestions), ("mua lan", False, ("múa lân", "mưa lan")))

    def test_user_can_insist_on_what_they_typed(self):
        self.assertEqual(self.reader.read("nguoi dan ong di xe dap", as_typed=True).text, "nguoi dan ong di xe dap")

    def test_search_survives_a_missing_model(self):
        self.assertEqual(PromptReader(BrokenRestorer()).read("nguoi dan ong di xe dap").text, "nguoi dan ong di xe dap")

    def test_model_may_only_add_accents(self):
        readings = ["múa lân", "Múa lân", "múa rồng", "mua lan", "mưa lan"]
        self.assertEqual(DiacriticRestorer._distinct("mua lan", readings), ["múa lân", "mưa lan"])


if __name__ == "__main__":
    unittest.main()
