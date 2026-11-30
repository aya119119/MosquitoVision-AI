# Finding real experts and a field team in Morocco

Only **public, institutional** information is listed here: teams and the published papers where they give a
contact address. Use the address printed on each paper (corresponding author) or the institution's official
channel. Do not look for private phone numbers or personal social-media accounts, and send a short, specific request.

## Who works on mosquitoes in Morocco (from published work)

| Team | What they do | Where to find the contact |
|---|---|---|
| **Institut National d'Hygiène (INH), Medical Entomology Laboratory, Rabat** (Ministry of Health) | National reference lab for mosquito vectors; Aedes albopictus surveillance, insecticide resistance | 2023 paper by Aboulfadl, Mellouki, Ameur, Faraj (corresponding author S. Aboulfadl): [doi.org/10.26502/acbr.50170351](https://www.doi.org/10.26502/acbr.50170351); 2019 study with C. Faraj: [PMC6392334](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6392334/) |
| **IAV Hassan II / ONSSA / Mohammed V University, Rabat** | First record of *Aedes albopictus* in Morocco (Rabat, 2015) | Bennouna et al., *Med Vet Entomol* 2017: [PubMed 27775162](https://pubmed.ncbi.nlm.nih.gov/27775162/) |
| **Faculty of Sciences Dhar El Mahraz, Fès** (with INH and a Fès nursing institute) | Larval surveys and seasonal dynamics in Fès-Meknès (Culex, Anopheles) | Mouatassem et al. 2021: [PMC9022750](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9022750/) |
| **Ibn Tofail University, Kénitra** (with the Sidi Slimane provincial health delegation) | Mosquito inventories in the Gharb, Sidi Slimane, 2016–2024 | [E3S Web of Conferences 2023](https://www.e3s-conferences.org/articles/e3sconf/abs/2023/44/e3sconf_apeem2023_01001/e3sconf_apeem2023_01001.html); [BIO Web of Conferences 2025](https://www.bio-conferences.org/10.1051/bioconf/202520001021) |
| **Abdelmalek Essaâdi University, Tétouan** | Updated mosquito checklist for northern Morocco (Aedes, Culex, Culiseta, Uranotaenia) | Jdiaa et al., *Journal of Entomological Society of Iran*: [article](https://jesi.areeo.ac.ir/article_135779_f1152f853b774db2f6abf6a6b8f387b5.pdf) |
| **Direction de l'Épidémiologie et de Lutte contre les Maladies (DELM)** and municipal hygiene offices (*Bureaux Municipaux d'Hygiène*) | Operational vector control: the real "field teams" | Official Ministry of Health channels; [le360 report](https://fr.le360.ma/societe/moustiques-urbains-au-maroc-vers-une-premiere-cartographie-des-especes-presentes-a-rabat-et_HUNNQLEJP5CTTKOPIKOTNIUBAI/) on who handles urban mosquitoes |

**Best first contacts:** the INH Medical Entomology Laboratory (experts able to verify genus from photos and field
findings) and, through your university supervisor, a municipal hygiene office (a field team to try the workflow).
A supervisor's introduction gets far more replies than a cold email.

## What to ask for (keep it small)

- **Expert:** review about 20–30 AI photo analyses and 2–5 field findings in the Expert portal (about 1 hour), and
  tell you whether the "where to look next" list makes sense to them.
- **Field team:** use the Investigations page on one or two routine visits they already plan, and say what is missing.

Both are free to decline. Nothing they submit is shown publicly without their agreement.

## Email template (French, then English)

**Objet : Demande d'avis d'expert, plateforme de surveillance des moustiques (projet étudiant)**

> Madame, Monsieur,
>
> Je suis étudiant(e) en [filière] à [université], sous la direction de [encadrant]. Dans le cadre de mon projet,
> j'ai développé MosquitoVision AI, un prototype de recherche qui (1) analyse des photos de moustiques (détection,
> contour, genre Aedes / Culex / Anopheles, avec un indicateur d'incertitude), (2) classe les zones où une
> surveillance supplémentaire serait la plus informative, à partir des données GBIF, et (3) permet d'enregistrer des
> visites de terrain validées par un expert. Le code et les résultats, y compris leurs limites, sont publics :
> https://github.com/aya119119/MosquitoVision-AI
>
> Me permettriez-vous de solliciter votre expertise pour environ une heure : vérifier une vingtaine d'identifications
> proposées par l'IA, et me dire si la liste des zones prioritaires vous paraît pertinente ? Aucune donnée ne serait
> publiée sans votre accord, et votre nom ne figurerait que si vous le souhaitez.
>
> Je vous remercie par avance de votre attention.
> [Nom, université, e-mail institutionnel]

**Subject: Request for expert feedback, mosquito surveillance platform (student project)**

> Dear Dr [Name],
>
> I am a [programme] student at [university], supervised by [supervisor]. For my project I built MosquitoVision AI,
> a research prototype that (1) analyses mosquito photos (detection, outline, Aedes / Culex / Anopheles genus with
> an uncertainty flag), (2) ranks places where extra surveillance would be most informative, using GBIF records, and
> (3) records field visits that an expert verifies. The code and results, including their limitations, are public:
> https://github.com/aya119119/MosquitoVision-AI
>
> Could I ask for about one hour of your expertise: checking around twenty AI identifications and telling me whether
> the list of priority areas makes sense to you? Nothing would be published without your agreement, and you would be
> named only if you wish.
>
> Thank you for considering this request.
> [Name, university, institutional email]

## When someone agrees
1. Create their expert token: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. Add it to `MV_EXPERT_TOKENS` in `.env` as `{"dr-their-name":"TOKEN"}` and restart the API.
3. Send the token privately (not by public chat). They sign in on the Expert portal and the Investigations page.
4. Record in the report who verified what and when: the history on each page shows it.
