// Keep one scorer alive in this tab. Until someone opens Demo, the rest of
// the static site continues to use ordinary links and browser navigation.
(() => {
  const demo = '/demo/';
  const demoOrigin = 'https://demo.pronunciada.dev';
  const paths = new Set([
    '/',
    demo,
    '/docs/',
    '/samples/',
    '/benchmarks/',
    '/benchmarks/device/',
    '/benchmarks/method/',
    '/benchmarks/languages/',
  ]);
  if (!paths.has(location.pathname)) return;

  const pages = new Map();
  // Keep icons rooted at the original address when history changes depth.
  document.head.querySelectorAll('link[rel$="icon"]').forEach((link) => (link.href = link.href));
  let path = location.pathname;
  let session = path === demo;
  let sequence = 0;
  const style = document.querySelector('head style');
  const metadata = [
    'title',
    'link[rel=canonical]',
    'meta[name=description]',
    'meta[property^="og:"]',
    'script[type="application/ld+json"]',
  ].join(',');
  function read(doc) {
    const header = doc.querySelector('header.top');
    const main = doc.querySelector('main');
    const css = doc.querySelector('head style');
    if (!header || !main || !css) throw Error('Not a site page');
    return {
      header,
      main,
      css: css.textContent,
      head: [...doc.head.querySelectorAll(metadata)],
      init: doc.querySelector('body > script[data-page-init]')?.textContent,
      scroll: 0,
    };
  }
  const first = read(document);
  first.init = null; // inline scripts on the initial document have already run
  pages.set(path, first);
  if (session) history.scrollRestoration = 'manual';

  // Prepare the lightweight practice UI after the current page has loaded.
  // Reuse the same pending request if the visitor clicks during startup.
  let pendingDemo;
  function load(next) {
    if (next !== demo) return fetchPage(next);
    return (pendingDemo ??= fetchPage(demo).catch((error) => {
      pendingDemo = null;
      throw error;
    }));
  }

  async function fetchPage(next) {
    if (pages.has(next)) return pages.get(next);
    const res = await fetch(next, {mode: 'same-origin', redirect: 'error'});
    if (!res.ok) throw Error('Page unavailable');
    const page = read(new DOMParser().parseFromString(await res.text(), 'text/html'));
    if (!pages.has(next)) pages.set(next, page);
    return pages.get(next);
  }

  async function warmDemo() {
    if (session || document.hidden || navigator.connection?.saveData) return;
    try {
      const page = await load(demo);
      if (session || document.body.contains(page.main)) return;
      page.main.style.display = 'none';
      document.body.append(page.main);
    } catch {
      // Normal navigation retries a failed speculative request.
    }
  }

  if (!session) {
    window.addEventListener('load', () => {
      if (window.requestIdleCallback) requestIdleCallback(warmDemo, {timeout: 1000});
      else setTimeout(warmDemo, 100);
    }, {once: true});
    const link = document.querySelector('header a[href$="/demo/"]');
    link?.addEventListener('pointerenter', warmDemo, {once: true});
    link?.addEventListener('focus', warmDemo, {once: true});
  }

  function leave(page) {
    page.scroll = scrollY;
    page.main.querySelectorAll('video,audio').forEach((media) => media.pause());
    page.main.querySelectorAll('button.playing').forEach((button) => button.click());
    if (path === demo) {
      // Removing or reparenting the iframe would destroy its WebAssembly heap.
      page.main.style.display = 'none';
    } else {
      page.main.remove();
    }
  }

  async function navigate(url, push) {
    const request = ++sequence;
    const next = url.pathname;
    if (path === next) return;
    if (path === demo) {
      pages.get(path).main.querySelector('iframe').contentWindow.postMessage('pause-demo', demoOrigin);
    }
    try {
      const page = await load(next);
      if (request !== sequence) return;
      const old = pages.get(path);
      leave(old);
      if (push) history.pushState(null, '', url);
      path = next;
      old.header.replaceWith(page.header);
      style.textContent = page.css;
      document.head.querySelectorAll(metadata).forEach((n) => n.remove());
      document.head.append(...page.head);
      page.main.style.display = '';
      if (!document.body.contains(page.main)) document.body.append(page.main);
      if (page.init) {
        // Only the same-origin homepage and samples page have a marked initializer.
        const script = document.createElement('script');
        script.textContent = page.init;
        document.body.append(script);
        script.remove();
        page.init = null;
      }
      page.main.setAttribute('tabindex', '-1');
      page.main.focus({preventScroll: true});
      window.scrollTo(0, push ? 0 : page.scroll);
    } catch {
      if (request === sequence) location.replace(url);
    }
  }

  document.addEventListener('click', (event) => {
    if (
      event.defaultPrevented ||
      event.button ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    const link = event.target.closest('a[href]');
    if (!link || link.target || link.hasAttribute('download')) return;
    const url = new URL(link.href);
    if (url.origin !== location.origin || url.search || url.hash || !paths.has(url.pathname)) return;
    if (!session && url.pathname !== demo) return;
    event.preventDefault();
    session = true;
    history.scrollRestoration = 'manual';
    navigate(url, true);
  });
  addEventListener('popstate', () => {
    if (session && paths.has(location.pathname)) navigate(new URL(location.href), false);
  });
})();
