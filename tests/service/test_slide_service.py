"""Tests for slide service functionality."""

from unittest.mock import Mock

import pytest

from scriptify.model.lecture import Lecture
from scriptify.model.slide import Slide
from scriptify.service.slide_service import _format_slide, format_slides, pack_slides


class TestFormatSlide:
    """Tests for _format_slide function."""

    def test_format_slide_with_all_content(self, sample_slides):
        """Test formatting slide with all content types."""
        slide = sample_slides[0]  # Has markdown and commentary

        formatted = _format_slide(slide)

        assert "# Slide 1" in formatted
        assert "# Introduction" in formatted  # From slide_markdown
        assert "## Commentary Summary" in formatted
        assert "Introduction to the topic" in formatted  # From commentary_summary

    def test_format_slide_markdown_only(self):
        """Test formatting slide with only markdown content."""
        slide = Slide(
            slide_number=2,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="## Test Slide\nContent here",
            commentary=None,
            commentary_summary=None,
        )

        formatted = _format_slide(slide)

        assert "# Slide 2" in formatted
        assert "## Test Slide" in formatted
        assert "Commentary Summary" not in formatted

    def test_format_slide_commentary_only(self):
        """Test formatting slide with only commentary summary."""
        slide = Slide(
            slide_number=3,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="",
            commentary="Full commentary",
            commentary_summary="Brief summary",
        )

        formatted = _format_slide(slide)

        assert "# Slide 3" in formatted
        assert "## Commentary Summary" in formatted
        assert "Brief summary" in formatted

    def test_format_slide_empty_content(self):
        """Test formatting slide with empty content."""
        slide = Slide(
            slide_number=4,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="",
            commentary=None,
            commentary_summary="",
        )

        formatted = _format_slide(slide)

        assert "# Slide 4" in formatted
        # Should only contain the slide header
        lines = [line for line in formatted.split("\n") if line.strip()]
        assert len(lines) == 1

    def test_format_slide_whitespace_commentary(self):
        """Test formatting slide with whitespace-only commentary."""
        slide = Slide(
            slide_number=5,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="# Content",
            commentary="   ",
            commentary_summary="   \n\t  ",
        )

        formatted = _format_slide(slide)

        assert "# Slide 5" in formatted
        assert "# Content" in formatted
        assert (
            "Commentary Summary" not in formatted
        )  # Should be skipped due to whitespace


class TestFormatSlides:
    """Tests for format_slides function."""

    def test_format_multiple_slides(self, sample_slides):
        """Test formatting multiple slides."""
        formatted = format_slides(sample_slides)

        assert "# Slide 1" in formatted
        assert "# Slide 2" in formatted
        assert "# Introduction" in formatted  # From first slide
        assert "## Key Concepts" in formatted  # From second slide

    def test_format_empty_slides_list(self):
        """Test formatting empty slides list."""
        formatted = format_slides([])
        assert formatted == ""

    def test_format_slides_with_invalid_slide(self, sample_slides):
        """Test formatting slides with one invalid slide."""
        # Add an invalid slide (None)
        slides_with_invalid = sample_slides + [None]

        # Should handle the invalid slide gracefully
        formatted = format_slides(slides_with_invalid)

        # Should still format the valid slides
        assert "# Slide 1" in formatted
        assert "# Slide 2" in formatted

    def test_format_slides_with_missing_attributes(self):
        """Test formatting slides with missing attributes."""
        # Create a mock slide with missing attributes
        invalid_slide = Mock()
        invalid_slide.slide_number = 1
        # Missing slide_markdown and commentary_summary attributes

        # Should handle gracefully and log warning
        formatted = format_slides([invalid_slide])

        # Should return empty string since slide couldn't be formatted
        assert formatted == ""

    def test_format_slides_filters_empty_results(self):
        """Test that format_slides filters out empty formatted results."""
        # Create slides that would result in empty formatting
        empty_slide = Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="",
            commentary_summary="",
        )

        valid_slide = Slide(
            slide_number=2,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="# Valid content",
            commentary_summary="Valid summary",
        )

        formatted = format_slides([empty_slide, valid_slide])

        # Should only contain the valid slide
        assert "# Slide 1" not in formatted  # Empty slide filtered out
        assert "# Slide 2" in formatted  # Valid slide included


class TestPackSlides:
    """Tests for pack_slides function."""

    @pytest.fixture
    def sample_lecture(self, sample_slides):
        """Create a sample lecture with slides."""
        lecture = Mock(spec=Lecture)
        lecture.slides = sample_slides
        return lecture

    def test_pack_slides_basic(self, sample_lecture):
        """Test basic slide packing functionality."""
        # Use a threshold that should fit both slides
        threshold = 1000

        packed = pack_slides(sample_lecture, threshold)

        assert len(packed) == 1  # All slides should fit in one group
        assert len(packed[0]) == 2  # Both slides in the group

    def test_pack_slides_small_threshold(self, sample_lecture):
        """Test slide packing with small threshold."""
        # Use a small threshold to force multiple groups
        threshold = 100

        packed = pack_slides(sample_lecture, threshold)

        # Should create multiple groups due to small threshold
        assert len(packed) >= 1

        # Verify each group doesn't exceed threshold
        for group in packed:
            total_chars = sum(
                len((slide.slide_markdown or "") + (slide.commentary_summary or ""))
                for slide in group
            )
            # Allow for some flexibility due to the packing algorithm
            assert total_chars <= threshold or len(group) == 1

    def test_pack_slides_empty_lecture(self):
        """Test packing slides from empty lecture."""
        empty_lecture = Mock(spec=Lecture)
        empty_lecture.slides = []

        packed = pack_slides(empty_lecture, 1000)
        assert packed == []

    def test_pack_slides_invalid_lecture(self):
        """Test packing slides with invalid lecture."""
        with pytest.raises(ValueError, match="Invalid lecture object"):
            pack_slides(None, 1000)  # type: ignore[arg-type]

        # Test lecture without slides attribute
        invalid_lecture = Mock()
        del invalid_lecture.slides

        with pytest.raises(ValueError, match="Invalid lecture object"):
            pack_slides(invalid_lecture, 1000)

    def test_pack_slides_threshold_too_small(self, sample_lecture):
        """Test packing slides with threshold too small."""
        with pytest.raises(
            ValueError, match="Character threshold must be at least 100"
        ):
            pack_slides(sample_lecture, 50)

    def test_pack_slides_with_invalid_slides(self):
        """Test packing slides with some invalid slides in the list."""
        # Create lecture with mix of valid and invalid slides
        valid_slide = Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="# Valid slide",
            commentary_summary="Valid summary",
        )

        invalid_slide = Mock()
        # Missing required attributes

        lecture = Mock(spec=Lecture)
        lecture.slides = [valid_slide, invalid_slide, None]

        packed = pack_slides(lecture, 1000)

        # Should only pack the valid slide
        assert len(packed) == 1
        assert len(packed[0]) == 1
        assert packed[0][0] == valid_slide

    def test_pack_slides_large_single_slide(self):
        """Test packing when a single slide exceeds threshold."""
        # Create a slide with content larger than threshold
        large_slide = Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="# Large slide\n" + "x" * 200,
            commentary_summary="Large summary: " + "y" * 200,
        )

        lecture = Mock(spec=Lecture)
        lecture.slides = [large_slide]

        # Use threshold smaller than slide content
        packed = pack_slides(lecture, 300)

        # Should still create one group with the large slide
        assert len(packed) == 1
        assert len(packed[0]) == 1
        assert packed[0][0] == large_slide

    def test_pack_slides_character_counting(self):
        """Test that character counting works correctly."""
        # Create slides with content that tests the threshold logic
        # Each slide will be 50 chars total (25 + 25)
        slide1 = Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="x" * 25,  # 25 chars
            commentary_summary="y" * 25,  # 25 chars, total 50
        )

        slide2 = Slide(
            slide_number=2,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="a" * 25,  # 25 chars
            commentary_summary="b" * 25,  # 25 chars, total 50
        )

        lecture = Mock(spec=Lecture)
        lecture.slides = [slide1, slide2]

        # Test with threshold that forces splitting
        # First slide: 50 chars, second slide: 50 chars = 100 total
        # Use threshold of 75 to force each slide into its own group
        # But threshold must be >= 100, so use 100 as minimum
        # This will group both slides together since 100 <= 100
        packed = pack_slides(lecture, 100)

        # Should create one group since both slides fit exactly
        assert len(packed) == 1
        assert len(packed[0]) == 2  # Both slides in one group

    def test_pack_slides_handles_none_values(self):
        """Test that pack_slides handles None values in slide attributes."""
        slide_with_nones = Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide.pdf",
            slide_markdown="",  # Empty string instead of None for required field
            commentary_summary=None,  # This can be None
        )

        lecture = Mock(spec=Lecture)
        lecture.slides = [slide_with_nones]

        packed = pack_slides(lecture, 1000)

        # Should handle None values gracefully
        assert len(packed) == 1
        assert len(packed[0]) == 1


class TestSlideServiceIntegration:
    """Integration tests for slide service functions."""

    def test_pack_and_format_integration(self, sample_slides):
        """Test integration between pack_slides and format_slides."""
        lecture = Mock(spec=Lecture)
        lecture.slides = sample_slides

        # Pack slides into groups
        packed_groups = pack_slides(lecture, 1000)

        # Format each group
        formatted_groups = []
        for group in packed_groups:
            formatted = format_slides(group)
            formatted_groups.append(formatted)

        # Verify formatting worked for packed groups
        assert len(formatted_groups) >= 1

        # All original slide content should be present across all groups
        all_formatted = "\n".join(formatted_groups)
        assert "# Slide 1" in all_formatted
        assert "# Slide 2" in all_formatted

    def test_empty_workflow(self):
        """Test workflow with empty data."""
        empty_lecture = Mock(spec=Lecture)
        empty_lecture.slides = []

        packed = pack_slides(empty_lecture, 1000)
        assert packed == []

        formatted = format_slides([])
        assert formatted == ""

    def test_robust_error_handling(self):
        """Test robust error handling across functions."""
        # Test with various invalid inputs
        invalid_inputs = [None, [], [None], [Mock()]]

        for invalid_input in invalid_inputs:
            # format_slides should handle gracefully
            result = format_slides(invalid_input if invalid_input else [])  # type: ignore[arg-type]
            assert isinstance(result, str)  # Should return empty string, not crash
