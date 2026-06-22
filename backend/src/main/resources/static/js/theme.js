(function() {
    const STORAGE_KEY = 'nq-theme';

    function getSavedTheme() {
        return localStorage.getItem(STORAGE_KEY);
    }

    function applyTheme(theme) {
        document.body.classList.remove('dark-mode', 'light-mode');
        document.body.classList.add(theme);
    }

    function initTheme() {
        const saved = getSavedTheme();
        if (saved === 'dark-mode' || saved === 'light-mode') {
            applyTheme(saved);
        }
    }

    function toggleTheme(opts) {
        const isDark = document.body.classList.contains('dark-mode');
        const newTheme = isDark ? 'light-mode' : 'dark-mode';
        const video = document.getElementById('themeToggleVideo');

        if (video) {
            const src = isDark ? '/videos/theme-dark-to-light.webm' : '/videos/theme-light-to-dark.webm';
            video.muted = true;
            video.src = src;
            video.currentTime = 0;
            video.play();

            video.onended = function() {
                applyTheme(newTheme);
                localStorage.setItem(STORAGE_KEY, newTheme);
                if (opts && opts.onToggle) opts.onToggle(newTheme);
            };
        } else {
            applyTheme(newTheme);
            localStorage.setItem(STORAGE_KEY, newTheme);
            if (opts && opts.onToggle) opts.onToggle(newTheme);
        }

        try {
            var coin = new Audio('/sounds/coin.mp3');
            coin.volume = 0.5;
            coin.play();
        } catch(e) {}
    }

    window.NQTheme = {
        init: initTheme,
        toggle: toggleTheme,
        get: getSavedTheme,
        apply: applyTheme
    };

    initTheme();
})();
