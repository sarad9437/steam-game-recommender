var NQAchievements = (function() {
    var STORAGE_KEY = 'nq-achievements';

    function getUnlocked() {
        try {
            return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
        } catch (e) { return []; }
    }

    function saveUnlocked(list) {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    }

    function unlock(id) {
        var unlocked = getUnlocked();
        if (unlocked.indexOf(id) !== -1) return false;
        unlocked.push(id);
        saveUnlocked(unlocked);
        return true;
    }

    function isUnlocked(id) {
        return getUnlocked().indexOf(id) !== -1;
    }

    function show(id, title, desc) {
        if (isUnlocked(id)) return;
        unlock(id);
        var el = document.getElementById(id);
        if (!el) {
            el = document.createElement('div');
            el.id = id;
            el.className = 'achievement-toast';
            el.innerHTML =
                '<div class="achievement-inner">' +
                    '<span class="achievement-icon">\uD83C\uDFC6</span>' +
                    '<div class="achievement-text">' +
                        '<span class="achievement-title">' + title + '</span>' +
                        (desc ? '<span class="achievement-desc">' + desc + '</span>' : '') +
                    '</div>' +
                '</div>';
            document.body.appendChild(el);
        }
        if (typeof ToastStack !== 'undefined') {
            ToastStack.push(id);
        } else {
            el.classList.add('show');
            setTimeout(function() { el.classList.remove('show'); }, 4000);
        }
    }

    function checkAndShow(id, title, desc) {
        if (!isUnlocked(id)) {
            show(id, title, desc);
        }
    }

    return { show: show, checkAndShow: checkAndShow, isUnlocked: isUnlocked };
})();
