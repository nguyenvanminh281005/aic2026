/** What this tab remembers about searches, so that going back shows them again without asking the server. */
const MAX_REMEMBERED = 20;

type Position = [left: number, top: number];

interface Remembered {
  result?: unknown;
  /** Scroll position of every element marked `data-scroll`. */
  scroll: Record<string, Position>;
}

const searches = new Map<string, Remembered>();
const lastUrls = new Map<string, string>();

function entry(url: string): Remembered {
  let found = searches.get(url);
  if (!found) {
    found = { scroll: {} };
    searches.set(url, found);
    if (searches.size > MAX_REMEMBERED) searches.delete(searches.keys().next().value!);
  }
  return found;
}

export const recallResult = (url: string) => searches.get(url)?.result;
export const rememberResult = (url: string, result: unknown) => {
  entry(url).result = result;
};
export const forgetSearch = (url: string) => searches.delete(url);

export const recallScroll = (url: string, id: string): Position => searches.get(url)?.scroll[id] ?? [0, 0];
export const rememberScroll = (url: string, id: string, position: Position) => {
  entry(url).scroll[id] = position;
};

/** The last search made on a page, for links that lead back to it. */
export const lastUrl = (pathname: string) => lastUrls.get(pathname) ?? pathname;
export const rememberUrl = (pathname: string, url: string) => {
  lastUrls.set(pathname, url);
};
