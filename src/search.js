import { readFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { embedTexts, getEmbeddingModel } from "../lib/llm.js";

const INDEX_PATH = resolve(process.cwd(), "data", "index.json");

/**
 * Calcule la similarité cosinus entre deux vecteurs de même longueur.
 * Formule : (A . B) / (||A|| * ||B||)
 * Résultat attendu : un nombre entre -1 et 1 (proche de 1 = sens très proche).
 */
export function similariteCosinus(a, b) {
  let produitScalaire = 0;
  let sommeCarresA = 0;
  let sommeCarresB = 0;

  for (let i = 0; i < a.length; i++) {
    produitScalaire += a[i] * b[i];
    sommeCarresA += a[i] * a[i];
    sommeCarresB += b[i] * b[i];
  }

  const normeA = Math.sqrt(sommeCarresA);
  const normeB = Math.sqrt(sommeCarresB);
  if (normeA === 0 || normeB === 0) return 0;

  return produitScalaire / (normeA * normeB);
}

export function chargerIndex() {
  if (!existsSync(INDEX_PATH)) {
    throw new Error("Index introuvable. Lance d'abord : npm run ingest");
  }
  const index = JSON.parse(readFileSync(INDEX_PATH, "utf8"));
  if (index.model !== getEmbeddingModel()) {
    console.warn(
      `Attention : l'index a été calculé avec "${index.model}", mais EMBEDDING_MODEL vaut "${getEmbeddingModel()}". Relance npm run ingest !`
    );
  }
  return index;
}

/**
 * Retourne les "topK" chunks les plus proches de la question.
 * Optionnel : filtrer par catégorie avant le calcul (pré-filtrage).
 */
export async function rechercheVectorielle(question, topK = 5, categorie = null) {
  const index = chargerIndex();
  const [vecteurQuestion] = await embedTexts(question);

  // 1. Pré-filtrage éventuel par catégorie.
  const chunks = categorie
    ? index.chunks.filter((c) => c.categorie === categorie)
    : index.chunks;

  // 2 et 3. Score de chaque chunk, tri décroissant, topK.
  return chunks
    .map((chunk) => ({ ...chunk, score: similariteCosinus(vecteurQuestion, chunk.vecteur) }))
    .sort((x, y) => y.score - x.score)
    .slice(0, topK);
}

// Exécution directe depuis le terminal : node src/search.js "ta question"
const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const question =
    process.argv.slice(2).join(" ") ||
    "Je n'arrive plus à freiner correctement";

  console.log(`Question : "${question}"\n`);

  rechercheVectorielle(question, 5)
    .then((resultats) => {
      for (const [i, item] of resultats.entries()) {
        console.log(
          `${i + 1}. [score ${item.score.toFixed(4)}] (${item.categorie}) ${item.titre}, ${item.source}`
        );
      }
    })
    .catch((err) => {
      console.error(err.message);
      process.exit(1);
    });
}
