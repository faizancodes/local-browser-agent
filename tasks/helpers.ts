// Shared assertion helpers for benchmark task checks.
import type { Page } from 'playwright'

/** True when `answer` contains every required substring (case-insensitive) or matches every RegExp. */
export const has = (answer: string, ...patterns: (string | RegExp)[]): boolean =>
  patterns.every((p) => (typeof p === 'string' ? answer.toLowerCase().includes(p.toLowerCase()) : p.test(answer)))

/** Strips all non-digit characters (useful for phone/ID comparisons). */
export const digits = (s: string): string => s.replace(/\D/g, '')

const MONTHS = [
  'jan(uary)?',
  'feb(ruary)?',
  'mar(ch)?',
  'apr(il)?',
  'may',
  'june?',
  'july?',
  'aug(ust)?',
  'sep(t(ember)?)?',
  'oct(ober)?',
  'nov(ember)?',
  'dec(ember)?',
]

// Non-English month names and stems across European, Asian, Middle Eastern, and African languages.
const LOCAL_MONTHS = [
  'leden|ledna|stycz|tammi|január|ocak|gennaio|enero|ianuarie|januari|jaanuar|januar|janvier|janeiro|janúar|sausi|siječ|ιανουαρ|січ|ב?ינואר|urtarril|xaneiro|gener|janvār|януари|јануар|eanáir|มกราคม',
  'únor|února|lut|helmi|február|şubat|subat|febbraio|febrero|februarie|februari|veebruar|februar|février|fevrier|fevereiro|febrúar|vasari|veljač|φεβρουαρ|лют|ב?פברואר|otsail|febreiro|febrer|februār|февруари|фебруар|feabhra|กุมภาพันธ์',
  'březen|března|marz|marca|maalis|március|mart|marzo|martie|mars|märts|marec|märz|março|marts|maret|kovo|ožuj|μαρτ|берез|ב?מרץ|martxo|març|март|maart|mac|machi|márta|มีนาคม|m[αa]ρτ',
  'duben|dubna|kwie|huhti|április|nisan|aprile|abril|aprilie|april|aprill|avril|apríl|balandž|trav|απριλ|квіт|ב?אפריל|apiril|aprīl|април|aprili|aibreán|เมษายน',
  'květ|maj|touko|május|mayıs|mayis|maggio|mayo|mai|maio|maí|máj|mei|geguž|svib|μα[ΐι]|трав|ב?מאי|maiatz|maig|maij|май|мај|bealtaine|พฤษภาคม',
  'červen(?!ec)|června|czerw|kesä|június|haziran|giugno|junio|iunie|juni|juuni|junij|juin|junho|júní|jún|biržel|lipanj|lipnj|ιουν|черв|ב?יוני|ekain|xuño|juny|jūnij|юни|јун|junie|meitheamh|มิถุนายน',
  'červenec|července|lip|heinä|július|temmuz|luglio|julio|iulie|juli|juuli|julij|juillet|julho|júlí|júl|liepos|srpanj|srpnj|ιουλ|лип|ב?יולי|uztail|xullo|juliol|jūlij|юли|јул|julie|julai|iúil|กรกฎาคม',
  'srp|sierp|elo|augusztus|ağustos|agustos|agosto|august|augusti|avgust|août|aout|ágúst|agustus|rugpjū|kolovoz|αυγουστ|серп|ב?אוגוסט|abuztu|agost|август|augustus|ogos|agosti|lúnasa|สิงหาคม|[αa][υύ]γουστ',
  'září|wrze|syys|szeptember|eylül|eylul|settembre|septiembre|setiembre|septembrie|september|septembre|setembro|septembra|rugsėj|rujan|rujn|σεπτεμβρ|верес|ב?ספטמבר|irail|setembre|septembr|септ|septemba|meán\\s+fómhair|กันยายน',
  'říj|paźdz|pazdz|loka|október|ekim|ottobre|octubre|octombrie|oktober|oktoober|octobre|outubro|októbra|spali|οκτωβρ|жовт|ב?אוקטובר|urri|oktobr|октоб|октом|oktoba|deireadh\\s+fómhair|ตุลาคม',
  'listopad|marras|november|kasım|kasim|novembre|noviembre|noiembrie|novembro|nóvember|novembra|lapkri|studen|νοεμβρ|листопад|ב?נובמבר|azaro|novembr|новем|ноем|novemba|samhain|พฤศจิกายน',
  'prosin|grud|joulu|december|aralık|aralik|dicembre|diciembre|decembrie|detsember|dezember|décembre|decembre|dezembro|desember|decembra|gruodž|δεκεμβρ|груд|ב?דצמבר|abendu|decembro|desembre|decembr|децем|декем|disember|desemba|nollaig|ธันวาคม',
]

/** Matches a calendar date in English, ISO, numeric, or localized formats. */
export const date = (d: number, m: number, y: number): RegExp => {
  const dd = String(d).padStart(2, '0')
  const mm = String(m).padStart(2, '0')
  const mo = `(${MONTHS[m - 1]}|${LOCAL_MONTHS[m - 1]})`
  return new RegExp(
    `((^|[^\\d])0?${d}(st|nd|rd|th)?\\.?\\s+(of\\s+|de\\s+)?${mo}\\S*\\.?,?\\s+(de\\s+|του\\s+|vuonna\\s+|พ\\.\\s?ศ\\.\\s*|พุทธศักราช\\s*)?${y}|${mo}\\S*\\.?\\s+0?${d}(st|nd|rd|th)?,?\\s+${y}|${y}\\.?,?\\s+(m\\.\\s+)?${mo}\\S*\\.?\\s+0?${d}(?!\\d)|${y}-${mm}-${dd}|(^|[^\\d])0?${d}\\.\\s?0?${m}\\.\\s?${y}|${y}\\s*(年|년)(\\s*[（(][^）)]*[）)])?\\s*0?${m}\\s*(月|월)\\s*0?${d}\\s*(日|일)|${y}/0?${m}/0?${d}(?!\\d)|(^|[^\\d])0?${d}\\s+tháng\\s+0?${m}\\s+năm\\s+${y}|${y}\\.?\\s*(gada|aasta)\\s+0?${d}\\.\\s*${mo}|${y}\\.\\s*0?${m}\\.\\s*0?${d}(?!\\d))`,
    'i',
  )
}

/** Matches a month and year in English, ISO, numeric, or localized formats. */
export const month = (m: number, y: number): RegExp => {
  const mm = String(m).padStart(2, '0')
  const mo = `(${MONTHS[m - 1]}|${LOCAL_MONTHS[m - 1]})`
  return new RegExp(
    `((?<![a-z])${mo}\\S*\\.?,?\\s+(of\\s+|de\\s+|του\\s+)?${y}|${y}-${mm}\\b|\\b${mm}[/.]${y}|${y}ko\\s+${mo}|${y}\\s*(年|년)(\\s*[（(][^）)]*[）)])?\\s*0?${m}\\s*(月|월))`,
    'i',
  )
}

/** Matches a number with or without thousands separators ("250,000", "250 000", "250000"). */
export const num = (n: string): RegExp =>
  new RegExp(`(^|[^\\d])${n.replace(/(\d)(?=(\d{3})+$)/g, '$1[\\s,.\\u00a0\\u202f]?')}(?![\\d]|[.,]\\d)`)

/** Matches a range between two years ("1880-1885", "1880–85", "1880 to 1885"). */
export const years = (a: number, b: number): RegExp =>
  new RegExp(`${a}\\.?\\s*(–|-|—|to|until|till|and|až|do)\\s*(${String(b).slice(0, 2)})?${String(b).slice(2)}(?!\\d)`, 'i')

/** Converts Thai digits ๐–๙ into Arabic digits 0–9. */
export const thai = (s: string): string => s.replace(/[๐-๙]/g, (c) => String(c.charCodeAt(0) - 0x0e50))

/**
 * Runs `fn(arg)` in every frame of `page` whose URL contains `urlPart` (or all frames if empty),
 * returning the first non-empty string result (5 s timeout per frame).
 */
export async function inFrames(
  page: Page,
  urlPart: string,
  fn: (arg: string) => string,
  arg: string,
): Promise<string> {
  for (const frame of page.frames()) {
    if (urlPart && !frame.url().includes(urlPart)) continue
    const value = await Promise.race([
      frame.evaluate(fn, arg).catch(() => ''),
      new Promise<string>((r) => setTimeout(() => r(''), 5000)),
    ])
    if (value) return value
  }
  return ''
}
