import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

// Serveur local compatible API OpenAI :
// - LM Studio      : http://127.0.0.1:1234/v1 (défaut)
// - llama.cpp      : http://127.0.0.1:8080/v1
// - Ollama         : http://127.0.0.1:11434/v1
const API_BASE_DEFAUT = "http://127.0.0.1:1234/v1";

/**
 * Charge les variables du fichier .env de l'atelier sans dépendance externe.
 * Une variable déjà définie dans le terminal garde la priorité.
 */
function loadEnv() {
  const envPath = fileURLToPath(new URL("../.env", import.meta.url));
  if (!existsSync(envPath)) return;
  for (const rawLine of readFileSync(envPath, "utf8").split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const eqIndex = line.indexOf("=");
    if (eqIndex === -1) continue;
    const key = line.slice(0, eqIndex).trim();
    // Retire les guillemets éventuels autour de la valeur
    const value = line.slice(eqIndex + 1).trim().replace(/^(["'])(.*)\1$/, "$2");
    process.env[key] ||= value;
  }
}

loadEnv();

function getApiBase() {
  return (process.env.LLM_API_BASE || API_BASE_DEFAUT).replace(/\/+$/, "");
}

/**
 * Clé facultative : Ollama n'en demande pas, LM Studio non plus par défaut.
 * On l'envoie uniquement si elle est renseignée (LM Studio protégé, vLLM, etc.).
 */
function getApiKey() {
  const key = process.env.LLM_API_KEY || process.env.OPENAI_API_KEY;
  return key && !key.includes("a-remplacer") ? key : "";
}

function modeleRequis(nom) {
  const modele = process.env[nom];
  if (!modele) {
    throw new Error(`Renseigne ${nom} dans le fichier .env (voir .env.example).`);
  }
  return modele;
}

export function getEmbeddingModel() {
  return modeleRequis("EMBEDDING_MODEL");
}

export function getChatModel() {
  return modeleRequis("CHAT_MODEL");
}

/**
 * Envoie une requête POST au serveur local et retourne la réponse JSON.
 * Certains serveurs répondent 200 avec un champ "error" : on le traite comme une erreur.
 */
async function post(chemin, body) {
  const url = `${getApiBase()}${chemin}`;
  const headers = { "Content-Type": "application/json" };
  const key = getApiKey();
  if (key) headers.Authorization = `Bearer ${key}`;

  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
  } catch (err) {
    const cause = err.cause?.code || err.message;
    throw new Error(
      `API locale injoignable sur ${url} (${cause}). Démarre ton serveur local ` +
        `(ex. "ollama serve") ou renseigne LLM_API_BASE dans .env.`
    );
  }

  const texte = await response.text();
  if (response.status === 401) {
    throw new Error(
      `Erreur API locale ${chemin} (401) : le serveur refuse la requête. ` +
        `Renseigne LLM_API_KEY dans .env. Détail : ${texte}`
    );
  }
  if (!response.ok) {
    throw new Error(`Erreur API locale ${chemin} (${response.status}) : ${texte}`);
  }
  const json = JSON.parse(texte);
  if (json.error) {
    throw new Error(`Erreur API locale ${chemin} : ${json.error.message}`);
  }
  return json;
}

/**
 * Calcule les vecteurs d'embedding d'un texte ou d'un tableau de textes.
 * Retourne un tableau de vecteurs (chacun est un tableau de nombres), dans l'ordre des textes.
 */
export async function embedTexts(texts) {
  const json = await post("/embeddings", {
    model: getEmbeddingModel(),
    input: Array.isArray(texts) ? texts : [texts],
  });
  // Le champ "index" donne la position du texte d'origine
  return json.data.sort((a, b) => a.index - b.index).map((item) => item.embedding);
}

/**
 * Appelle le modèle de langage (LLM) local avec un tableau de messages et retourne sa réponse.
 */
export async function chatCompletion(messages) {
  const json = await post("/chat/completions", {
    model: getChatModel(),
    temperature: 0.2,
    messages,
  });
  return json.choices[0].message.content?.trim() || "";
}
