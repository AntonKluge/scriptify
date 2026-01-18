"""Model for lecture data."""

from pydantic import BaseModel

from .slide import Slide


class Lecture(BaseModel):
    """Lecture data."""

    title: str
    slides: list[Slide]
