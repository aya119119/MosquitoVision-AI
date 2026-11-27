# Prompt for Google Stitch (paste it, then iterate)

Design a responsive web dashboard called **MosquitoVision - Vector Surveillance Support**.
Style: professional public-health analytics tool. Dark navy background (#0F1B2D), teal accent (#14B8A6), light text,
small clear cards, clean charts, rounded corners, plenty of space. Typography: modern sans-serif.
Genus colours (use consistently): Aedes orange #E67E22, Anopheles green #2E8B57, Culex purple #7D3C98, uncertain grey #7F8C8D.

Create 5 connected screens with a left sidebar (Overview, Identify, Map, Expert review, About):
1. **Overview:** four stat cards (Observations, Verified, Pending review, Needs review), a bar chart of predicted genus distribution,
   a weekly observations line chart.
2. **Identify:** large image upload area, optional "share approximate location" checkbox, and a result card with the predicted genus,
   a confidence meter plus three small bars for the three classes, an image-quality badge, an amber banner
   "Uncertain prediction - expert verification recommended", a short public-health note, and a status chip "Pending verification".
3. **Map:** a full-height map with coloured circular markers, filter bar on top (genus, status, date range, hide simulated),
   a legend (genus colours, verified ring, dashed outline = SIMULATED DEMO DATA), and a counter "N observations shown".
4. **Expert review:** a queue list on the left; on the right the selected image, AI prediction with probabilities,
   and buttons Confirm, Correct (genus dropdown), Unidentifiable, plus a notes field.
5. **About:** model card with accuracy, per-class recall, parameters, confidence threshold, and a limitations list.
Add a small footer on every screen: "Surveillance-support prototype. Genus-level identification only. Not a diagnosis and not a disease-risk tool."
After generating, I will export HTML/Tailwind and DESIGN.md.
