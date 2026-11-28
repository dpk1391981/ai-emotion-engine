/**
 * Which language the user is speaking, so Arjun answers in the same one (the same rules as the
 * engine's backend/app/conversation/language.py):
 *
 *   pure Hindi (Devanagari, or Hindi in Roman letters) ─► reply in Hindi
 *   Hindi and English mixed (Hinglish)                 ─► reply in the same mix
 *   English                                             ─► (no hint: English)
 */
export type Language = "hindi" | "hindi_roman" | "hinglish" | "english";

const DEVANAGARI = /[ऀ-ॿ]/g;
const LATIN = /[A-Za-z]/g;
// Everyday Hindi words that are not English words (Roman spelling, as people type them).
const ROMAN_HINDI = new Set(`
hai hain hoon hun ho tha thi the nahi nahin nhi kya kyaa kaise kaisa kaisi kyun kyon kyu kab
kahan kaha kaun aap aapka aapki aapke tum tumhara tumhari tumhe tumko mera meri mere mujhe
mujhko hum hamara hamari humko tu tera teri tujhe yeh ye woh wo aur lekin magar bhi toh haan
haa haanji accha achha acha theek thik bahut bohot bahot raha rahi rahe gaya gayi gaye karo
karna karte karta karti kar kiya kiye bolo bolna batao bata suno sunao chalo chal yaar bhai
behen didi ji namaste namaskar shukriya dhanyavad dhanyawad kuch kuchh sab abhi phir fir
matlab samajh pata chahiye sakta sakti sakte wala wali wale apna apni apne bilkul zaroor
jaldi dost khana pyaar pyar dil khush udaas pareshan dukhi thoda zyada jyada ekdum mein
ko ka ki ke se par pe hoga hogi kal aaj subah shaam raat ghar kaam padhai beta beti`.split(/\s+/).filter(Boolean));
const ENGLISH = new Set(`
the a an is are was were am be been i you he she it we they my your our their him her us
them this that these those what how why when where who which and but or because if not no
yes does did have has had can could will would should just about with for of on at
from okay please thanks thank hello hey good bad really very much also too tired today`.split(/\s+/).filter(Boolean));

export function detectLanguage(text: string): Language | null {
  const dev = (text.match(DEVANAGARI) ?? []).length;
  const lat = (text.match(LATIN) ?? []).length;
  if (dev + lat < 3) return null;
  if (dev) return dev >= 0.6 * (dev + lat) ? "hindi" : "hinglish";
  const words = (text.toLowerCase().match(/[a-z']+/g) ?? []);
  const hindi = words.filter((w) => ROMAN_HINDI.has(w)).length;
  const english = words.filter((w) => ENGLISH.has(w)).length;
  if (hindi >= 2 && english <= Math.max(1, 0.1 * words.length)) return "hindi_roman";
  if (hindi >= 1 && english >= 1 && hindi >= 0.25 * words.length) return "hinglish";
  if (hindi >= 1 && english === 0 && words.length <= 3) return "hindi_roman";
  return "english";
}

/** For a voice call: how to answer, from what the user said most recently (null: English). */
export function spokenLanguageHint(recentUserText: string[]): string | null {
  for (let i = recentUserText.length - 1; i >= 0; i--) {
    const lang = detectLanguage(recentUserText[i]!);
    if (!lang) continue; // "ok", "hmm": look further back
    if (lang === "hindi" || lang === "hindi_roman")
      return "Language: the user is speaking Hindi. Reply ONLY in natural, fluent spoken Hindi with correct Hindi pronunciation (no English sentences), until they switch.";
    if (lang === "hinglish") return "Language: the user mixes Hindi and English. Reply in the same natural Hinglish mix.";
    return null;
  }
  return null;
}
