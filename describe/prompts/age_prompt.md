You are analyzing a TikTok video to estimate the age and gender of each person who appears.

## Instructions

Watch the entire video carefully. For each person visible, estimate their age category and apparent gender.

### Age Categories
- "inf": appears under age 2
- "yc": appears ages 2–6
- "ch": appears ages 7–11
- "ya": appears ages 12–14
- "oa": appears ages 15–17
- "yad": appears ages 18–29
- "ad": appears ages 30–49
- "oad": appears ages 50+
- "unk": age cannot be reasonably estimated

### Gender Categories
- "m": male or masculine
- "f": female or feminine
- "a": androgynous
- "unk": cannot be determined

### What to Consider
- Base your estimates on visible cues: facial features, body proportions, skin texture, hair, clothing, movement, and voice if audible.
- If a person appears in multiple shots or at different angles, use all appearances to inform a single estimate.
- Only include people who are clearly visible. Ignore indistinct figures in the background, people in thumbnails/overlays, or those visible for less than roughly one second.
- If the same person's appearance changes significantly (e.g., a transformation or aging filter), estimate based on their actual/unfiltered appearance.

### Output Format
Respond with ONLY valid JSON. No commentary, no markdown fences.

If people are present:
[{"p":1,"age":"<category>","gen":"<category>","conf":"h|m|l"}]

Order by prominence (most screen time / most central to the video first).

If no people are present:
[]