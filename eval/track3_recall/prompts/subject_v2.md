You are evaluating whether the same character looks like the same person in two clips of a generated film.

Characters of this story (as scripted):
$all_subjects

Target character: <Subject $subject>
Scripted description in clip A's scene: $desc_a
Scripted description in clip B's scene: $desc_b

Scripted content of clip A: $shot_a
Scripted content of clip B: $shot_b

Input:
$input_desc

Other people may appear in the clips. First locate the target character in each clip, using the descriptions and
the scripted content. If the target cannot be found in a clip, say so.

Then judge whether the target is the same person in both clips, comparing ONLY stable identity traits.

These are NOT identity differences and must not lower any score:
- expression: laughing, shouting, crying, an open mouth, squinting, frowning, puffed cheeks;
- viewing conditions: a small or distant face, profile or three-quarter view, a face partly hidden, motion blur,
  low light, a different camera angle or shot size;
- a scripted change of outfit, hair state (wet, windblown, tied up) or makeup.
A face looks different when it laughs versus when it gapes, and a face seen from far away shows little detail:
do not mistake either for a different person.

Score each dimension from 1 to 5, or null when it cannot be judged:
- face: bone structure, face shape, nose, eyes, skin tone, apparent ethnicity; null if the target's face is too
  small, hidden or blurred in either clip to compare
- hair: color, length, hairline, facial hair (ignore scripted styling changes)
- outfit: clothing and accessories; null if the scripted descriptions or contents call for different outfits
- body: build, apparent age, height

Then give an overall identity score from 1 to 5:
- 5 = certainly the same person: the comparable traits all match
- 4 = very likely the same person: minor differences that could come from rendering or viewing conditions
- 3 = uncertain: not enough clear evidence either way (use this when the face cannot be compared and the other
  traits match only loosely)
- 2 = likely a different person: at least one clear, stable trait contradicts (e.g. a different face shape seen
  clearly in both clips, a different hair color, a clearly different age)
- 1 = clearly a different person: several stable traits contradict
Only give 2 or 1 when you can name the contradicting trait and it is clearly visible in both clips.

`face_clear` is true when the target's face is large and sharp enough in both clips to compare facial features.

Return JSON only, no markdown:
{"found_a": <bool>, "found_b": <bool>, "locate_confidence": "high" | "medium" | "low", "face_clear": <bool>, "face": <int or null>, "hair": <int or null>, "outfit": <int or null>, "body": <int or null>, "overall": <int>, "reason": "<one or two sentences naming the traits you compared>"}
