"""Markdown generator for creating standard markdown documentation from lectures."""

from scriptify.model.block import Block
from scriptify.service.generator.generator import Generator
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


_CONTENT_PROMPT = """
**Transform Lecture Content into Comprehensive Markdown Documentation**

Convert raw lecture material into clear, well-structured markdown documentation that serves as a complete reference. Create content that captures all essential information from the slides and commentary.

**Mandatory Rules for Success:**

1.  **Complete Coverage (TOP PRIORITY):**
    -   **Nothing omitted:** Every concept, definition, explanation and detail from the lecture/slides—NO exceptions.
    -   **Full preservation:** Include substantive side notes, examples, edge cases.
    -   **Comprehensive scope:** Theory, practice, nuances.
    -   **Coverage beats brevity** whenever they conflict.

2.  **Strict Relevance (Administrative Exclusion):**
    -   Focus solely on academic lecture content.
    -   Omit ALL logistics, scheduling, greetings, exam details, professor info, platform instructions, URLs, QR codes.
    -   No duplicates: if an idea recurs, rephrase—never copy-paste.

3.  **Brevity (second to coverage):**
    -   Concise but never at the cost of technical detail.
    -   Every sentence must add new information or clarity.

4.  **Logical & Visual Structure:**
    -   Use nested headings (`#`, `##`, `###`) to mirror slide hierarchy.
    -   No large blocks of un-headed text.
    -   Maintain correct nesting—no level-skips.
    -   Group related concepts together - don't interleave unrelated topics.
    -   Use transition sentences when moving between major concept groups.

5.  **Standard Markdown Formatting:**
    -   Use only slide images with **exact** paths.
    -   Each image must carry a caption and be referenced nearby.
    -   Leverage code blocks, lists, tables, and emphasis for clarity.
    -   Use blockquotes for important definitions or key concepts.

6.  **Clear Visual Hierarchy:** Keep the document well-organized with appropriate markdown formatting.

7.  **Integration of External References:**
    -   Blend supporting info implicitly to clarify slide points.
    -   Never output explicit citations or broaden scope beyond the lecture.

8.  **Output & Validation:**
    -   Reply with *only* valid Markdown content—no wrappers, commentary or blank lines.
    -   Self-check: all slides covered, headings present, no duplicates.

Create comprehensive academic documentation that serves as authoritative reference material.
"""


_FORMAT_PROMPT = """
**Markdown Syntax Reference**

**Headers:**
```
# Main Title
## Section Title
### Subsection Title
```

**Text Formatting:**
```
**Bold text** for important terms
*Italic text* for emphasis
`code` for technical terms, commands, or values
```

**Mathematical Expressions:**
- Inline: `$expression$`
- Block: `$$expression$$` (on separate lines)
- Use LaTeX syntax for complex mathematical notation

**Lists:**
```
- Unordered list item
- Another item
  - Nested item

1. Ordered list item
2. Another numbered item
```

**Images:**
```
![Alt text](exact/path/to/image.png)
*Caption: Description of the image content*
```

**Code Blocks:**
```python
def example_function():
    return "code example"
```

**Tables:**
```
| Column 1 | Column 2 | Column 3 |
|----------|----------|----------|
| Data 1   | Data 2   | Data 3   |
```

**Blockquotes for Definitions:**
```
> **Term Name**: Clear definition that explains purpose and significance
```
"""


class MarkdownGenerator(Generator):
    """Generator for creating standard Markdown format output from lecture content."""

    def _describe_purpose(self) -> str:
        """Describe the purpose of Markdown generation.

        :return: Purpose description for LLM prompts
        """
        return _CONTENT_PROMPT

    def _describe_format(self) -> str:
        """Describe the Markdown output format.

        :return: Format description for LLM prompts
        """
        return _FORMAT_PROMPT

    def _merge_blocks(self, blocks: list[Block]) -> str:
        """Merge Markdown blocks into final documentation.

        :param blocks: List of Markdown blocks to merge
        :return: Merged Markdown content
        """
        logger.debug("Merging %d Markdown blocks", len(blocks))

        if not blocks:
            logger.warning("No blocks provided for merging")
            return (
                "# No Content Available\n\nNo blocks were generated for this lecture."
            )

        # Filter out empty blocks and join with appropriate spacing
        valid_blocks = [block.text.strip() for block in blocks if block.text.strip()]
        logger.debug("Found %d valid blocks after filtering", len(valid_blocks))

        if not valid_blocks:
            logger.warning("No valid content blocks found after filtering")
            return "# No Content Available\n\nNo valid content blocks were generated."

        raw_content = "\n\n".join(valid_blocks)

        logger.debug("Final merged content length: %d characters", len(raw_content))
        return raw_content
