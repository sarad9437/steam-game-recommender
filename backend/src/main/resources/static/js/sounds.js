window.NQSounds = (function() {
    function playCoinSound() {
        var audio = document.getElementById('coinSound');
        if (audio) {
            audio.currentTime = 0;
            audio.play().catch(function(){});
        }
    }

    function toggleTheme(opts) {
        NQTheme.toggle(opts || {});
    }

    return {
        playCoinSound: playCoinSound,
        toggleTheme: toggleTheme
    };
})();
