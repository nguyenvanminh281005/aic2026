"""Sample prompts for the start page.

They are searched once at start-up, so a first visitor gets an answer at once, even while the models sleep.
Any request for the same prompt with default settings gets that stored answer.
"""

from loguru import logger

from backend.app.schemas import TextSearch, TextSearchResult

# One per kind of video or prompt: scene, on-screen headline, missing accents, lion dance, lecture slide, English.
PROMPTS = (
    ("Bản tin", "đám đông che ô đứng xem thác nước đục cuồn cuộn"),
    ("Tiêu đề tin", "đánh bạc xóc đĩa ở Gia Lai"),
    ("Gõ không dấu", "nguoi lai xe may loi qua duong ngap nuoc"),
    ("Múa lân", "múa lân vàng trên cột cao giữa ban ngày"),
    ("Bài giảng", "sơ đồ phả hệ di truyền bệnh ở người"),
    ("Tiếng Anh", "a chef plating food in a restaurant kitchen"),
)


class Examples:
    def __init__(self, prompts=PROMPTS):
        self.prompts = prompts
        self._answers: dict[str, TextSearchResult] = {}

    def prepare(self, search) -> None:
        """`search` answers a TextSearch. A failure only means the prompts are searched normally later."""
        try:
            self._answers = {query: search(TextSearch(query=query)) for _, query in self.prompts}
            logger.info(f"{len(self._answers)} sample prompts answered")
        except Exception as exc:
            logger.warning(f"Sample prompts are not ready: {exc}")

    def answer(self, params: TextSearch) -> TextSearchResult | None:
        return self._answers.get(params.query) if params == TextSearch(query=params.query) else None

    def cards(self) -> list[dict]:
        """Prompts that found something, with their best frame as the picture."""
        return [
            {"label": label, "query": query, "image_url": self._answers[query].frames[0].image_url}
            for label, query in self.prompts
            if query in self._answers and self._answers[query].frames
        ]


examples = Examples()
