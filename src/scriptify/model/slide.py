"""Model for slide data."""

from typing import Optional

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self


class Slide(BaseModel):
    """Slide data."""

    slide_number: int = Field(ge=0)

    # Timing
    from_sec: float
    to_sec: float

    # The slide itself, either as a path to pdf or a path to a png
    slide_path: str
    slide_markdown: str

    # What the professor said on the slide
    commentary: Optional[str] = None
    commentary_summary: Optional[str] = None

    @model_validator(mode="after")
    def check_to_sec_after_from_sec(self) -> Self:
        """Validate that to_sec is after from_sec."""
        if self.from_sec >= self.to_sec:
            raise ValueError("to_sec must be after from_sec")
        return self
