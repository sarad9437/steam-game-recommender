const selectedGames = new Set();
const MIN_SEARCH_LENGTH = 2;

function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
}


function updateSkillIssue(count) {
    const el = document.getElementById('skillIssueText');
    if (el) {
        el.textContent = count === 0 ? 'Skill issue?' : '';
    }
}


document.getElementById('searchInput').addEventListener('input', function () {

    const query = this.value.trim().toLowerCase();
    const grid = document.getElementById('gameGrid');
    const placeholder = document.getElementById('searchPlaceholder');
    if (query.length < MIN_SEARCH_LENGTH) {

        document.querySelectorAll('.game-card')
            .forEach(c => c.remove());

        placeholder.style.display = 'block';

        if (query.length === 1) {
            placeholder.innerHTML = `
                <div class="terminal-cursor warning">>_</div>
                <p>One more letter. Your keyboard is literally right there.</p>
            `;
        } else {
            placeholder.innerHTML = `
                <div class="radar-pulse"></div>
                <p>Type a game title. The algorithm is ready.</p>
            `;
        }

        updateResultsCount(0, 0);
        return;
    }

    placeholder.style.display = 'none';
    document.querySelectorAll('.game-card')
        .forEach(c => c.remove());
    const filteredInfo = ALL_GAMES_INFO.filter(g =>
        g.name.toLowerCase().includes(query)
    );
    const shownGames = filteredInfo.slice(0, 50);
    shownGames.forEach(gameInfo => {

        const game = gameInfo.name;
        const imageUrl = gameInfo.image_url;
        const isSelected = selectedGames.has(game);

        const card = document.createElement('div');
        card.className = 'game-card' + (isSelected ? ' selected' : '');
        card.dataset.game = game;
        card.onclick = () => toggleGame(card);

        card.innerHTML = `
            <div class="game-card-image-container">
                ${imageUrl
                    ? `<img src="${escapeHtml(imageUrl)}" class="game-card-image" alt="${escapeHtml(game)}" onerror="this.style.display='none'">`
                    : `<div class="game-icon-fallback">рџЋ®</div>`
                }
            </div>
            <div class="game-card-overlay"></div>
            <div class="game-name">${escapeHtml(game)}</div>
            <div class="selected-check" style="display: ${isSelected ? 'flex' : 'none'}">вњ“</div>
        `;

        grid.appendChild(card);
    });

    updateResultsCount(shownGames.length, filteredInfo.length);
});



function updateResultsCount(shown, total) {

    let counter = document.getElementById('resultsCount');

    if (!counter) {
        counter = document.createElement('div');
        counter.id = 'resultsCount';
        counter.className = 'results-count';
        document.getElementById('gameGrid').before(counter);
    }

    if (total === 0) {
        const currentQuery = document.getElementById('searchInput').value.trim();
        counter.textContent = currentQuery.length >= MIN_SEARCH_LENGTH
            ? "Out of 11,470 games, that one isn't here. Maybe go outside. Touch some grass."
            : '';
    } else if (total > shown) {
        counter.textContent = `Showing ${shown} of ${total} results. Do not be shy, write some more.`;
    } else {
        counter.textContent = `${total} games found.`;
    }
}



function toggleGame(card) {

    const gameName = card.dataset.game;
    const checkBadge = card.querySelector('.selected-check');

    if (selectedGames.has(gameName)) {
        selectedGames.delete(gameName);
        card.classList.remove('selected');
        if (checkBadge) checkBadge.style.display = 'none';
    } else {
        selectedGames.add(gameName);
        card.classList.add('selected');
        if (checkBadge) checkBadge.style.display = 'flex';
    }

    updateSelectedDisplay();
}



function updateSelectedDisplay() {
    const count = selectedGames.size;

    const countEl = document.getElementById('count');
    if (countEl) countEl.textContent = count;

    const skillEl = document.getElementById('skillIssueText');
    if (skillEl) skillEl.textContent = count === 0 ? 'Skill issue?' : '';

    const btn = document.getElementById('recommendBtn');
    if (btn) btn.disabled = count === 0;

    let selectedDisplay = document.getElementById('selectedDisplayPanel');
    if (!selectedDisplay && count > 0) {
        selectedDisplay = document.createElement('div');
        selectedDisplay.id = 'selectedDisplayPanel';
        selectedDisplay.className = 'selected-display-panel';
        document.getElementById('gameGrid').before(selectedDisplay);
    }

    if (count === 0) {
        if (selectedDisplay) selectedDisplay.innerHTML = '';
        return;
    }

    selectedDisplay.innerHTML = `
        <div class="selected-label">Your Current Submissions:</div>
        <div class="selected-tags">
            ${Array.from(selectedGames).map(game => `
                <span class="selected-tag">
                    ${escapeHtml(game)}
                    <button onclick="removeGame('${game.replace(/'/g, "\\'")}')" class="remove-tag">&times;</button>
                </span>
            `).join('')}
        </div>
    `;
}



function removeGame(gameName) {

    selectedGames.delete(gameName);

    const card = document.querySelector(`[data-game="${gameName}"]`);
    if (card) {
        card.classList.remove('selected');
        const checkBadge = card.querySelector('.selected-check');
        if (checkBadge) checkBadge.style.display = 'none';
    }

    updateSelectedDisplay();
}



function getRecommendations() {

    if (selectedGames.size === 0) return;

    document.getElementById('loadingOverlay')
        .style.display = 'flex';

    const params = new URLSearchParams();
    selectedGames.forEach(game =>
        params.append('likedGames', game)
    );

    params.append('topK', '10');

    window.location.href = '/recommendations?' + params.toString();
}