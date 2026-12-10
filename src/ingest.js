import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { resolve, basename } from "node:path";
import { embedTexts, getEmbeddingModel } from "../lib/llm.js";

const CORPUS_DIR = resolve(process.cwd(), "corpus");
const DATA_DIR = resolve(process.cwd(), "data");
const INDEX_PATH = resolve(DATA_DIR, "index.json");

/**
 * Découpe un fichier Markdown du corpus en chunks logiques : un chunk par section "## ".
 * Cette fonction est fournie. Lis-la, puis regarde le résultat dans data/index.json.
 *
 * Chaque chunk garde son texte brut et ses métadonnées :
 *   { id, source, categorie, titre, texte }
 */
function decouperEnChunks(nomFichier, contenu) {
  const matchCategorie = contenu.match(/^Catégorie\s*:\s*(.+)$/m);
  const categorie = matchCategorie ? matchCategorie[1].trim() : "general";

  // Tout ce qui précède le premier "## " est l'en-tête du fichier : on l'ignore.
  const sections = contenu.split(/\r?\n## /).slice(1);

  return sections.map((section, index) => {
    const [premiereLigne, ...autresLignes] = section.split(/\r?\n/);
    const titre = premiereLigne.trim();
    const corps = autresLignes.join("\n").trim();
    return {
      id: `${nomFichier}#${index + 1}`,
      source: nomFichier,
      categorie,
      titre,
      // Le titre reste dans le texte : sans lui, le modèle d'embedding ne sait pas
      // de quoi parle un passage comme "Elle coûte 25 euros par personne".
      texte: `${titre}\n\n${corps}`,
    };
  });
}

async function main() {
  const fichiers = readdirSync(CORPUS_DIR)
    .filter((f) => f.endsWith(".md"))
    .sort();

  const chunks = [];
  for (const fichier of fichiers) {
    const contenu = readFileSync(resolve(CORPUS_DIR, fichier), "utf8");
    const morceaux = decouperEnChunks(basename(fichier), contenu);
    chunks.push(...morceaux);
  }

  console.log(`${fichiers.length} fichiers lus -> ${chunks.length} chunks prêts à indexer.`);

  // 1. Tous les vecteurs en un seul appel au serveur local.
  const vecteurs = await embedTexts(chunks.map((c) => c.texte));
  // 2. Chaque vecteur vient s'ajouter à son chunk, dans l'ordre des textes envoyés.
  const chunksAvecVecteurs = chunks.map((chunk, i) => ({ ...chunk, vecteur: vecteurs[i] }));

  // 3. L'index : le texte reste la donnée source, le vecteur une donnée dérivée.
  const index = {
    model: getEmbeddingModel(),
    createdAt: new Date().toISOString(),
    dimensions: vecteurs[0].length,
    chunks: chunksAvecVecteurs,
  };

  mkdirSync(DATA_DIR, { recursive: true });
  writeFileSync(INDEX_PATH, JSON.stringify(index, null, 2));
  console.log(
    `Index écrit dans ${INDEX_PATH} : ${chunks.length} chunks, ${index.dimensions} dimensions, modèle "${index.model}".`
  );
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
