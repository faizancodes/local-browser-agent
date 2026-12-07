// Which addresses a run may open: its allowed sites (a site covers its subdomains) and the sign-in
// pages of the common identity providers, so a "Sign in with…" button can work on any site.

// Is this host the site or one of its subdomains?
function belongsTo(host: string, site: string): boolean {
  const d = host.replace(/^\./, '').toLowerCase()
  const s = site.toLowerCase()
  return d === s || d.endsWith(`.${s}`)
}

// Is this host allowed? A site covers its subdomains
export const hostAllowed = (host: string, sites: string[]) => sites.some((s) => belongsTo(host, s))

// Only the sign-in part of each provider: accounts.google.com, not myaccount.google.com;
// github.com/login, not the rest of GitHub.
const SIGN_IN_PAGES: { host: RegExp; path?: RegExp }[] = [
  { host: /^accounts\.google\.com$/ },
  { host: /^accounts\.youtube\.com$/ }, // part of Google's sign-in redirects
  { host: /^login\.(microsoftonline|microsoft|live)\.com$/ },
  { host: /^appleid\.apple\.com$/ },
  { host: /^github\.com$/, path: /^\/(login|session|sessions\/|login\/oauth)/ },
  { host: /^(www\.|m\.)?facebook\.com$/, path: /^\/(login|v[\d.]+\/dialog\/oauth|dialog\/oauth)/ },
  { host: /^(www\.)?linkedin\.com$/, path: /^\/(oauth|uas\/login|login|checkpoint)/ },
  { host: /^(x|twitter)\.com$/, path: /^\/(i\/oauth2|i\/flow\/login|login)/ },
  { host: /\.(okta|oktapreview|auth0|onelogin)\.com$/ },
]

export function isSignInPage(url: URL): boolean {
  const host = url.hostname.toLowerCase()
  return url.protocol === 'https:' && SIGN_IN_PAGES.some((p) => p.host.test(host) && (!p.path || p.path.test(url.pathname)))
}
