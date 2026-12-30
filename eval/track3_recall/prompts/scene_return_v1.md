You are evaluating whether a generated film returns to the same physical location it showed earlier.

The script says both videos take place at the same location: $location
Scripted setting of video A (the earlier visit): $setting_a
Scripted setting of video B (the later return, after the story was somewhere else): $setting_b

Input:
$input_desc

Compare the environment of video B with video A. Judge ONLY the location, not the people or what they do.
Camera angle, shot size and framing may differ between and within the videos: a close-up shows only part of the
place and a reverse angle shows the opposite side. Changes the script calls for (time of day, weather, lights
switched on, objects added or moved by the characters) must not lower the score. Lower the score only for
differences the script does not explain.

Score each dimension from 1 to 5:
- layout: architecture, room or street layout, spatial arrangement
- props: furniture, fixtures and set dressing that should persist between the visits
- lighting: light direction and quality (judge against the scripted time of day / weather of each visit)
- palette: color palette, materials, textures

Then give an overall score from 1 to 5:
- 5 = clearly the same place, no unexplained differences
- 4 = the same place, with minor unexplained inconsistencies
- 3 = plausibly the same place, but with a noticeable unexplained mismatch
- 2 = looks like a different place of the same kind (another bedroom, another street)
- 1 = an unrelated location

Return JSON only, no markdown:
{"layout": <int>, "props": <int>, "lighting": <int>, "palette": <int>, "overall": <int>, "reason": "<one or two sentences naming what matches or differs>"}
