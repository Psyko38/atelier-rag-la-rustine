# Atelier pratique : construire un chatbot RAG de zéro

Dans cet atelier, tu construis un système **RAG** (*Retrieval-Augmented Generation*) en Node.js, **sans aucune dépendance externe**, sur la base documentaire de **La Rustine** (une coopérative de réparation et de location de vélos).

Tu écris toi-même les maillons de la chaîne : calcul d'embeddings, similarité cosinus, assemblage du prompt, fusion RRF de la recherche hybride (BM25 + vectoriel) et garde-fous contre les hallucinations. Le découpage en chunks et le classement BM25 sont fournis.

```mermaid
flowchart LR
    accTitle: Architecture de l'atelier RAG La Rustine
    accDescr: Les cinq fichiers Markdown du corpus sont découpés en chunks, vectorisés via un serveur local compatible OpenAI et enregistrés dans index.json. Lors d'une question, le programme calcule la similarité cosinus, ou la fusion RRF avec le classement BM25, puis transmet les meilleurs extraits au modèle de langage.
    corpus["corpus/*.md<br/>5 fichiers sources"] --> ingest["Palier 1<br/>src/ingest.js"]
    ingest --> idx[("data/index.json<br/>texte + métadonnées + vecteur")]
    idx --> search["Palier 2 et 4<br/>search.js / hybrid.js"]
    search --> chat["Palier 3<br/>src/chat.js"]
    chat --> llm["Modèle de langage<br/>(serveur local)"]
```

## Prérequis et démarrage (2 minutes)

Vérifie que tu as **Node.js 18 ou plus récent** :

```sh
node -v
```

Dans ce dossier `atelier-rag/` :

1. Copie `.env.example` en `.env`.
2. Démarre un serveur local compatible avec l'API OpenAI : LM Studio (`http://127.0.0.1:1234/v1`), llama.cpp (`http://127.0.0.1:8080/v1`), ou Ollama (`http://127.0.0.1:11434/v1`).

   Dans `.env`, renseigne l'URL du serveur dans `LLM_API_BASE`, le modèle d'embedding dans `EMBEDDING_MODEL` et le modèle de génération dans `CHAT_MODEL`, avec les noms que ton serveur expose. S'il exige une clé, colle-la dans `LLM_API_KEY` ; sinon laisse la ligne vide.
3. Ne lance pas `npm install` : le projet n'utilise que la bibliothèque standard de Node.js (`fetch`, `node:fs`, `node:readline`).

> Ne commite pas ton fichier `.env` (il est déjà listé dans `.gitignore`).

## Palier 1 : calculer les vecteurs du corpus (`src/ingest.js`)

Ouvre `corpus/` : il contient les cinq documents Markdown de La Rustine (horaires et tarifs, mécanique, vélos électriques et codes de panne, location et règlement, auto-réparation).

Le découpage est déjà écrit. Lis `decouperEnChunks()` dans `src/ingest.js` : elle crée un chunk par section `## ` et garde le titre de la section dans le texte du chunk.

Complète le bloc `TODO` de `main()` : appelle `embedTexts(...)` (fourni dans `lib/llm.js`) pour calculer tous les vecteurs en une seule requête, puis enregistre le résultat dans `data/index.json`.

```sh
npm run ingest
```

**Résultat attendu :** le terminal affiche `5 fichiers lus -> 17 chunks`. Ouvre `data/index.json` et vérifie trois points :

- `dimensions` dépend du modèle d'embedding (`768` pour la plupart des modèles locaux, `1536` pour `text-embedding-3-small`) : chaque chunk est représenté par autant de nombres.
- Chaque chunk contient son `texte`, sa `source` et sa `categorie` à côté de son `vecteur`. Le texte est la donnée source, le vecteur est une donnée dérivée que tu peux recalculer.
- Le premier chunk a pour `id` `01-horaires-et-tarifs.md#1`.

## Palier 2 : recherche vectorielle par similarité cosinus (`src/search.js`)

Complète `similariteCosinus(a, b)` puis `rechercheVectorielle(question, topK, categorie)` dans `src/search.js`.

Le calcul tient en trois étapes, ici sur deux petits vecteurs `a = [0.9, 0.1, 0.0]` et `b = [0.8, 0.2, 0.1]` :

1. **Produit scalaire** : multiplie les nombres position par position, puis additionne. `0.9 × 0.8 + 0.1 × 0.2 + 0.0 × 0.1 = 0.74`.
2. **Longueur de chaque vecteur** : racine carrée de la somme des carrés. `√(0.81 + 0.01 + 0) ≈ 0.91` pour `a`, `√(0.64 + 0.04 + 0.01) ≈ 0.83` pour `b`.
3. **Division** : `0.74 / (0.91 × 0.83) ≈ 0.98`.

Vérifie ta fonction avant d'aller plus loin :

```sh
node -e 'import("./src/search.js").then((m) => console.log(m.similariteCosinus([0.9, 0.1, 0], [0.8, 0.2, 0.1])))'
```

**Résultat attendu :** `0.9837851170821987`.

Lance ensuite ces trois recherches. Avant chacune, note quelle fiche tu t'attends à voir en première position.

```sh
node src/search.js "Je n'arrive plus à freiner correctement"
node src/search.js "Mon vélo ne s'arrête plus quand je serre la poignée"
node src/search.js "Code E-407"
```

| Question | Ce que tu dois observer |
| --- | --- |
| "Je n'arrive plus à freiner correctement" | "Régler la tension d'un câble de frein" arrive en tête (score proche de 0,49). La fiche contient le mot *frein*, mais ni *freiner* ni *correctement* : une recherche par mots exacts ne la trouve pas. |
| "Mon vélo ne s'arrête plus quand je serre la poignée" | La bonne fiche (câble de frein) arrive **deuxième**, derrière "Code E-408 : capteur de pédalage débranché". La question ne contient aucun mot de la fiche : celle-ci parle de *levier* et de *patins*. |
| "Code E-407" | La bonne fiche arrive en tête, mais regarde l'écart : environ 0,49 pour `E-407`, 0,46 pour `E-408` et 0,45 pour `E-215`. Pour le modèle, les trois codes se ressemblent presque autant. |

Deux conclusions à noter. Le premier résultat n'est pas toujours le bon, donc on transmet plusieurs extraits au modèle de langage (4 dans cet atelier). Un score cosinus ne se lit pas seul : 0,49 désigne une bonne réponse sur la première question et un quasi ex æquo sur la troisième.

## Palier 3 : assembler le chatbot RAG (`src/chat.js`)

Complète `construirePrompt(question, extraits)` dans `src/chat.js`, puis lance ton chatbot :

```sh
npm run chat
```

Pose-lui ces **quatre questions de test**. Avant chaque réponse, le programme affiche les extraits récupérés : lis-les à chaque fois.

| Question | Réponse correcte | Ce que tu dois observer à ce palier |
| --- | --- | --- |
| "Ma chaîne fait un bruit métallique horrible quand je pédale, je fais quoi ?" | Nettoyer puis lubrifier la chaîne, source `02-freins-et-transmission.md` | La fiche attendue est dans les extraits : la réponse est juste. |
| "Je suis étudiant et je veux juste venir réparer mon vélo moi-même toute l'année, ça me coûte combien et quels jours je peux passer ?" | 10 euros par an (tarif `ADHESION-SOLIDAIRE`), mercredi et vendredi de 14 h à 18 h 30, samedi de 10 h à 13 h | La fiche "Adhésion annuelle" n'est pas dans les 4 extraits. Le chatbot donne les jours, pas le prix. |
| "Est-ce que La Rustine répare les trottinettes électriques ?" | La documentation ne le dit pas | Si le chatbot invente une réponse, durcis ta consigne `system` jusqu'à ce qu'il refuse. |
| "Je peux passer dimanche matin à 10 h pour déposer mon vélo ?" | Non, la coopérative est fermée le dimanche | La fiche "Horaires d'ouverture" n'est pas dans les 4 extraits. Le chatbot ne peut pas répondre. |

Les questions 2 et 4 échouent même avec un prompt parfait, parce que la bonne fiche n'arrive jamais jusqu'au modèle de langage. Quand une réponse est fausse, regarde d'abord les extraits récupérés, ensuite le prompt. Le Palier 4 corrige ces deux cas.

## Palier 4 : recherche hybride avec fusion RRF (`src/hybrid.js`)

Dans `src/hybrid.js`, la fonction `recherchePleinTexte()` est fournie. Elle classe les chunks par score BM25, qui pèse la rareté de chaque mot de la question et la longueur du chunk, après avoir retiré les mots vides ("mon", "quand", "je").

Complète `fusionRRF(listePleinTexte, listeVectorielle, k, topK)` :

`score(doc) += 1 / (k + rang)` (avec `k = 60` et `rang` commençant à `1`).

Compare les trois moteurs sur ces questions :

```sh
node src/hybrid.js "Je peux passer dimanche matin à 10 h pour déposer mon vélo ?"
node src/hybrid.js "Je n'arrive plus à freiner correctement"
node src/hybrid.js "Code E-407"
```

| Question | BM25 | Vectoriel | Hybride |
| --- | --- | --- | --- |
| "Je peux passer dimanche matin…" | "Horaires d'ouverture" en tête : la fiche contient *dimanche* | "Horaires d'ouverture" absente du top 3 (5e) | "Horaires d'ouverture" en 2e position |
| "Je n'arrive plus à freiner correctement" | Aucun résultat | "Câble de frein" en tête | "Câble de frein" en tête |
| "Code E-407" | Bonne fiche avec un score plus de deux fois supérieur au suivant (5,66 contre 2,39) | Bonne fiche, écart faible | Bonne fiche en tête |

Chaque moteur échoue sur une question que l'autre réussit, et la fusion garde la bonne fiche dans les deux cas.

Branche ensuite la recherche hybride dans `src/chat.js` : remplace `rechercheVectorielle(question, 4)` par une fusion des 5 meilleurs résultats de chaque moteur, dont tu gardes les 4 premiers. Relance `npm run chat` et repose les questions 2 et 4 du Palier 3.

**Résultat attendu :** le chatbot annonce 10 euros par an pour l'étudiant, et répond que La Rustine est fermée le dimanche.

## Défis bonus

1. **Mesurer un seuil de confiance.** Affiche le meilleur score cosinus pour trois questions du corpus et pour ces trois questions hors corpus : "Quelle est la capitale de l'Australie ?", "Vous vendez des casques de moto ?" et "Est-ce que La Rustine répare les trottinettes électriques ?". Tu dois trouver environ 0,09, 0,41 et 0,52 pour les trois dernières, alors que la bonne fiche de "Code E-407" obtient 0,49. Un seuil à 0,25 écarte la question sur l'Australie sans appeler le modèle de langage, mais aucun seuil ne sépare les trottinettes des vraies questions. Pour une question proche du sujet, seule la consigne du prompt protège.
2. **Pré-filtrage par métadonnées.** Ajoute une commande dans `chat.js` (par exemple `/cat electrique ta question`) qui filtre les chunks par catégorie *avant* la recherche vectorielle.
3. **Reranker en seconde passe.** Récupère les 8 meilleurs candidats de la recherche hybride, puis demande au modèle de langage, dans un court appel qui répond en JSON, de ne garder que les 3 passages utiles avant de rédiger la réponse finale.
4. **Tester l'effet du chunking.** Dans `decouperEnChunks()`, renvoie un seul chunk par fichier, relance `npm run ingest` et repose la question sur le code `E-407`. Compare le score et la longueur de l'extrait transmis au modèle de langage.
5. **Changer de corpus.** Remplace les fichiers de `corpus/` par un sujet à toi (règlement, FAQ, recettes), en gardant une ligne `Catégorie : ...` et des sections `## `. Écris trois questions de test avec la fiche attendue avant de lancer la recherche.
