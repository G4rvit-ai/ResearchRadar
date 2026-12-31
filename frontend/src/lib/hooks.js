import { useCallback, useEffect, useState } from "react";

function readStorage(storage, key, fallback) {
  try {
    const raw = storage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function useStorageState(storageKey, initialValue, storage = "session") {
  const store = storage === "local" ? window.localStorage : window.sessionStorage;
  const [value, setValue] = useState(() => readStorage(store, storageKey, initialValue));

  useEffect(() => {
    try {
      store.setItem(storageKey, JSON.stringify(value));
    } catch {
      // Storage can be unavailable in private browsing; state still works in memory.
    }
  }, [store, storageKey, value]);

  const reset = useCallback(() => setValue(initialValue), [initialValue]);
  return [value, setValue, reset];
}

export function useHashRoute(validRoutes, defaultRoute = "home") {
  const parse = useCallback(() => {
    const candidate = window.location.hash.replace(/^#\/?/, "").split("?")[0];
    return validRoutes.includes(candidate) ? candidate : defaultRoute;
  }, [validRoutes, defaultRoute]);

  const [route, setRoute] = useState(parse);

  useEffect(() => {
    const onHashChange = () => setRoute(parse());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [parse]);

  const navigate = useCallback(
    (nextRoute) => {
      const target = validRoutes.includes(nextRoute) ? nextRoute : defaultRoute;
      if (parse() === target) {
        setRoute(target);
      } else {
        window.location.hash = `/${target}`;
      }
      window.scrollTo({ top: 0, behavior: "auto" });
    },
    [defaultRoute, parse, validRoutes],
  );

  return [route, navigate];
}

export function useMediaQuery(query) {
  const [matches, setMatches] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia(query).matches : false,
  );
  useEffect(() => {
    const media = window.matchMedia(query);
    const listener = () => setMatches(media.matches);
    listener();
    media.addEventListener("change", listener);
    return () => media.removeEventListener("change", listener);
  }, [query]);
  return matches;
}
