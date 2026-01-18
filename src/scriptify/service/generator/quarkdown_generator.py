"""Quarkdown generator for creating markdown documentation from lectures."""

from scriptify.model.block import Block
from scriptify.service.generator.generator import Generator
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


_CONTENT_PROMPT = """
**Transform Lecture Content into Comprehensive Quarkdown Documentation**

Convert raw lecture material into self-contained, pedagogically sound documentation. Create content so complete and clear that the original slides and possible comments become unnecessary.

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

5.  **Visuals & Quarkdown Formatting:**
    -   Use only slide images with **exact** paths.
    -   Each image must carry a caption, be referenced nearby, and never appear back-to-back without heading/text between.
    -   **CRITICAL:** Tabs—not spaces—inside all Quarkdown special blocks.
    -   Leverage callouts, grids and styled text for clarity.

6.  **Quarkdown as Canvas:** Keep the document visually engaging; exploit Quarkdown features fully.

7.  **Integration of External References:**
    -   Blend supporting info implicitly to clarify slide points.
    -   Never output explicit citations or broaden scope beyond the lecture.

8.  **Output & Validation:**
    -   Reply with *only* valid Quarkdown XML blocks—no wrappers, commentary or blank lines.
    -   Self-check: all slides covered, headings present, no duplicates, document compiles warning-free.

Create comprehensive academic documentation that serves as authoritative reference material.
"""


_FORMAT_PROMPT = """
# Quarkdown Note-Writing Guide

## Core Syntax Elements

### Basic Formatting
- Use standard markdown headers (`#`, `##`, `###`) for hierarchical organization
- Bold important terms with `**text**`
- Use inline code with backticks for technical terms, commands, or values
- Use lists with `-` or `1.` for bullet points, highlight the first descriptive words of each bullet in bold if they are important.
- Math expressions: inline with `$ expression $` or block with `$ expression $` on its own line. There must be one space before and after the `$` sign. Use LaTeX syntax for complex expressions.

### Special Quarkdown Elements

**Callout Boxes:**
```
.box {Title Text} type:{type}
	Content of the callout box
```
- **CRITICAL**: Inner content must be tab-indented (not spaces)
- As type you can use `tip`, `note` or `warning`, it needs to be in curly braces.

**Grid Layouts:**
```
.grid columns:{2} gap:{4cm}
	.center
		.text {Column 1 Title} size:{medium}
		.align alignment:{start}
			- List items

	.center
		.text {Column 2 Title} size:{medium} color:{MIDNIGHTBLUE}
		.align alignment:{start}
			- List items
```
- **CRITICAL**: Each nesting level requires tab indentation

**Images:**
```
![alt text](path/to/image.png "Caption text")
!(80%)[alt text](path/to/image.png "Caption text")  // With size percentage
```

**Code blocks:**
```
.code lang:{language}
	Code block content
```

**Centered Content:**
```
.center
	Content to center
```
- **CRITICAL**: Content must be tab-indented

## Writing Style Guidelines

1. **Structure First**: Begin sections with overview concepts before diving into details
2. **Define Early**: Introduce key terms in callout boxes when first mentioned
3. **Layer Complexity**: Progress from simple concepts to advanced implementations
4. **Visual Support**: Include diagrams after explaining concepts they illustrate
5. **Trade-offs**: Always discuss advantages, disadvantages, and alternatives
6. **Practical Focus**: End sections with real-world applications or considerations
7. **Formatting Discipline**: Use bullet lists for 3–7-item enumerations and fenced code blocks for ≥2-line code. Avoid decorative emphasis.

## Content Organization Pattern

1. **Introduction**: What problem does this solve?
2. **Core Concepts**: Fundamental principles and definitions
3. **Implementation**: How it works in practice
4. **Variations**: Different approaches and their trade-offs
5. **Performance**: Efficiency considerations and optimizations
6. **Modern Context**: Current best practices and evolution

## Technical Writing Conventions

- Use precise technical language without unnecessary jargon
- Include concrete examples with specific numbers/sizes
- Reference performance characteristics (time complexity, space usage)
- Compare approaches using structured lists or tables
- Highlight critical warnings about common mistakes

## Example Patterns

**Defining a concept:**
```
.box {Term Name} type:{note}
    Brief, clear definition of the term that explains its purpose and significance
```

**Comparing approaches:**
```
- **Approach A**: Description
  - **Pros**: Specific benefits
  - **Cons**: Specific drawbacks
  - **Use when**: Specific scenarios
```

**Technical details with math:**
```
The formula calculates as:
.center
  $ \text{Result} = \text{Component A} + \text{Component B} $
```

## Key Principles

1. **Clarity over cleverness**: Explain complex topics simply
2. **Examples reinforce concepts**: Follow explanations with concrete examples
3. **Visual hierarchy**: Use formatting to guide reader attention
4. **Completeness**: Cover edge cases and failure scenarios
5. **Practical relevance**: Connect theory to real implementations

## Critical Formatting Rules

- **Indentation**: Always use tabs (not spaces) for Quarkdown element nesting
- **Math spacing**: Maintain space padding around `$` delimiters
- **Asset paths**: Use exact image paths as provided in source material
"""


class QuarkdownGenerator(Generator):
    """Generator for creating Quarkdown format output from lecture content."""

    def _describe_purpose(self) -> str:
        """Describe the purpose of Quarkdown generation.

        :return: Purpose description for LLM prompts
        """
        return _CONTENT_PROMPT

    def _describe_format(self) -> str:
        """Describe the Quarkdown output format.

        :return: Format description for LLM prompts
        """
        return _FORMAT_PROMPT

    def _merge_blocks(self, blocks: list[Block]) -> str:
        """Merge Quarkdown blocks into final documentation.

        :param blocks: List of Quarkdown blocks to merge
        :return: Merged Quarkdown content
        """
        logger.debug("Merging %d Quarkdown blocks", len(blocks))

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
