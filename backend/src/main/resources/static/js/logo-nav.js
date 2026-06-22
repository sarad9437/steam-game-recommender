
(function() {
    'use strict';

    function initLogoNavigation() {
        const logoSelectors = [
            '.header-logo',
            '.db-nav-logo-img',
            '.cs-nav-logo-img',
            '.rec-nav-logo-img',
            '.auth-logo a',
            'a[href="/"]:has(img[alt="Next Quest"])',
            'a[href="/welcome"]:has(img)'
        ];

        document.querySelectorAll(logoSelectors.join(',')).forEach(function(link) {
            if (link.tagName !== 'A') return;

            link.addEventListener('click', function(e) {
                if (this.href.includes('/welcome') && this.href.includes('returnTo=')) {
                    return;
                }

                e.preventDefault();
                var currentPath = window.location.pathname + window.location.search;
                var returnTo = encodeURIComponent(currentPath);
                window.location.href = '/welcome?returnTo=' + returnTo;
            });
        });
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initLogoNavigation);
    } else {
        initLogoNavigation();
    }
})();
