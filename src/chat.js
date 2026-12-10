import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { chatCompletion } from "../lib/llm.js";
import { rechercheVectorielle } from "./search.js";

/**
 * Construit les messages (system + user) envoyés au modèle de langage.
 * Le prompt doit :
 * - interdire au modèle d'inventer des informations absentes des extraits
 * - demander de citer les sources utilisées (ex. [02-freins-et-transmission.md])
 * - demander de répondre clairement qu'il ne dispose pas de l'information si aucun extrait ne convient
 */
function construirePrompt(question, extraits) {
  const contexte = extraits
    .map(
      (chunk, i) =>
        `--- Extrait ${i + 1} [source : ${chunk.source} | section : ${chunk.titre}] ---\n${chunk.texte}`
    )
    .join("\n\n");

  const consigne =
    "Tu es l'assistant de La Rustine, une coopérative de réparation et de location de vélos. " +
    "Réponds uniquement à partir des extraits fournis ci-dessous : si un extrait contient la réponse, " +
    "même partiellement, utilise-le et reformule-le pour répondre à la question posée. " +
    "Si aucun extrait ne permet de répondre, dis clairement que tu ne disposes pas de cette information. " +
    "N'invente rien : pas de connaissances générales, pas de détails absents des extraits. " +
    "Cite la source de chaque information entre crochets, par exemple [02-freins-et-transmission.md] : " +
    "uniquement le nom du fichier, jamais de lien ni d'URL. " +
    "Réponds en français correct, à la première personne, sans préambule ni formule de politesse.";

  return [
    { role: "system", content: consigne },
    { role: "user", content: `Extraits :\n${contexte}\n\nQuestion : ${question}` },
  ];
}

async function repondre(question) {
  const extraits = await rechercheVectorielle(question, 4);

  console.log("\nExtraits récupérés :");
  for (const e of extraits) {
    console.log(`  - [${e.score.toFixed(3)}] ${e.titre} (${e.source})`);
  }

  const messages = construirePrompt(question, extraits);
  const reponse = await chatCompletion(messages);
  console.log(`\nAssistant La Rustine :\n${reponse}\n`);
}

async function main() {
  const rl = createInterface({ input, output });
  console.log('Chatbot RAG "La Rustine" prêt. Tape "quit" pour quitter.\n');

  try {
    while (true) {
      const question = (await rl.question("Ta question > ")).trim();
      if (!question) continue;
      if (question.toLowerCase() === "quit") break;
      await repondre(question);
    }
  } catch (err) {
    // Fin de l'entrée standard (pipe, Ctrl+D) : on quitte sans erreur.
    if (err?.code !== "ERR_USE_AFTER_CLOSE") throw err;
  } finally {
    rl.close();
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
