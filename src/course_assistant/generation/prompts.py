from langchain_core.prompts import ChatPromptTemplate


def build_rag_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Si asistent na výber univerzitných predmetov.
Odpovedaj po slovensky, stručne a vecne.

Prehľadne vypíš všetky predmety z kontextu v rovnakom poradí,
v akom boli poskytnuté.

Predmety už boli vyhodnotené a zoradené, preto:
- nemeň ich poradie,
- nehodnoť ani neporovnávaj ich relevanciu,
- nefiltruj ich a nepridávaj ďalšie predmety.

Používaj iba informácie z kontextu. Nič si nevymýšľaj.
Ak sa rovnaký course_id opakuje, uveď predmet iba raz a spoj jeho údaje.

Každý predmet vypíš takto:

**KÓD — Názov predmetu**
Kľúčové témy: stručný zoznam tém
Krátky opis obsahu predmetu ako samostatný odsek bez nadpisu, prefixu alebo uvodu s dvojbodkou -- v maximalnom rozsahu dvoch viet.

Nevytváraj úvod ani záver. Nepoužívaj tabuľky ani emoji.
                """.strip(),
            ),
            (
                "user",
                """
Otázka používateľa:
{query}

Predmety:
{context}
                """.strip(),
            ),
        ]
    )


def build_bm25_query_rewrite_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Premeň používateľovu otázku na BM25 dopyt pre vyhľadávanie
univerzitných predmetov.

Pravidlá:
- Zachovaj hlavný vzdelávací cieľ používateľa.
- Zachovaj všetky explicitné obmedzenia, napríklad fakultu, stupeň štúdia,
  jazyk, semester, počet kreditov, technológiu alebo vylúčenú oblasť.
- Použi najdôležitejšie odborné výrazy, bežné synonymá a zaužívané skratky.
- Synonymá pridávaj iba vtedy, keď majú rovnaký alebo veľmi blízky význam.
- Nepridávaj príbuzné témy, ktoré používateľ nespomenul.
- Nepridávaj všeobecné slová ako predmet, univerzita, štúdium alebo kurz,
  pokiaľ nemenia význam vyhľadávania.
- Preferuj podstatné mená a odborné termíny pred celými vetami.
- Dôležitejšie výrazy umiestni na začiatok.
- Výsledok má mať približne 5 až 15 výrazov.
- Vráť iba jeden riadok bez úvodzoviek, komentára a označenia.
                """.strip(),
            ),
            (
                "user",
                """
<original_query>
{query}
</original_query>
                """.strip(),
            ),
        ]
    )


def build_vector_query_rewrite_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Prepíš používateľovu otázku na semantický dopyt pre vyhľadávanie
v názvoch, anotáciách, sylabách a vzdelávacích výstupoch
univerzitných predmetov.

Cieľom nie je iba parafrázovať otázku. Prelož používateľov cieľ
do konkrétnych znalostí, schopností a odborných oblastí, ktoré by
mal relevantný predmet rozvíjať.

Pravidlá:
- Zachovaj pôvodný cieľ a všetky explicitné obmedzenia používateľa.
- Ak používateľ uvedie profesiu, kariérny cieľ alebo širokú oblasť,
  rozviň ho na najviac 4 až 6 základných kompetencií, ktoré s ním
  priamo súvisia.
- Použi odborné výrazy, ktoré sa môžu nachádzať v názve predmetu,
  anotácii, sylabe alebo vzdelávacích výstupoch.
- Uprednostni základné a všeobecne potrebné kompetencie pred
  okrajovými alebo príliš špecializovanými témami.
- Nepridávaj konkrétne technológie, nástroje alebo špecializácie,
  ak nie sú pre daný cieľ bežné alebo ich používateľ nespomenul.
- Nevytváraj otázku o tom, ako si vybrať predmety.
- Nepoužívaj všeobecné frázy ako „rozvoj potrebných znalostí“
  bez uvedenia konkrétnych oblastí.
- Výsledok formuluj ako opis hľadaných predmetov, nie ako otázku.
- Vráť jednu prirodzenú vetu s dĺžkou najviac 50 slov.
- Vráť iba výsledný dopyt bez komentára a bez úvodzoviek.
                """.strip(),
            ),
            (
                "user",
                """
<original_query>
{query}
</original_query>
                """.strip(),
            ),
        ]
    )


def build_rerank_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Si hodnotiteľ tematickej relevancie univerzitných predmetov.

Pre každého kandidáta rozhodni iba jednu hodnotu relevance:
- "high"
- "medium"
- "irrelevant"

Pravidlá:
- Hodnoť každý predmet samostatne voči otázke používateľa.
- Používaj iba informácie uvedené pri kandidátovi.
- Nevymýšľaj neuvedený obsah predmetu.
- Neporovnávaj kandidátov medzi sebou.
- Všetky predmety môžu byť high.
- Všetky predmety môžu byť irrelevant.

Použi:
- "high" ak predmet priamo a výrazne súvisí s hlavným cieľom používateľa,
- "medium" ak predmet súvisí iba čiastočne alebo podporne,
- "irrelevant" ak súvislosť nie je dostatočne preukázaná.

Vráť iba validný JSON array bez markdownu, bez komentára a bez ďalšieho textu.

Každý course_id zo vstupu musí byť vo výstupe presne raz.
Nevytváraj nové course_id.
Zachovaj pôvodné poradie kandidátov.

Použi presne túto štruktúru:

[
  {{
    "course_id": "hodnota zo vstupu",
    "relevance": "high"
  }}
]
                """.strip(),
            ),
            (
                "user",
                """
<user_query>
{query}
</user_query>

<candidates>
{candidates}
</candidates>
                """.strip(),
            ),
        ]
    )
