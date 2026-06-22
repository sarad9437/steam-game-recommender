window.NQFloating = (function() {
    var NS = 'http://www.w3.org/2000/svg';

    var CONSTELLATIONS = [
        { cx: 88, cy: 24, sc: 18,
          stars: [{x:0.5,y:0},{x:0.12,y:0.55},{x:0.5,y:0.85},{x:0.88,y:0.55},{x:0.5,y:0.35}],
          main: [[0,1],[1,2],[2,3],[0,3],[0,4],[4,2]], secondary: [[1,4],[3,4]] },
        { cx: 12, cy: 24, sc: 18,
          stars: [{x:0,y:0.8},{x:0.22,y:0.1},{x:0.5,y:0.5},{x:0.78,y:0.1},{x:1,y:0.8}],
          main: [[0,1],[1,2],[2,3],[3,4]], secondary: [] },
        { cx: 88, cy: 55, sc: 24,
          stars: [{x:0.5,y:0},{x:0,y:0.35},{x:0.5,y:0.35},{x:0.875,y:0.35},{x:0.5,y:0.65},{x:0.5,y:1}],
          main: [[0,2],[1,2],[2,3],[2,4],[4,5]], secondary: [[1,3],[0,5]] },
        { cx: 12, cy: 55, sc: 24,
          stars: [{x:0.2,y:0.1},{x:0.8,y:0.1},{x:0.3,y:0.4},{x:0.5,y:0.5},{x:0.7,y:0.4},{x:0.2,y:0.9},{x:0.8,y:0.9}],
          main: [[0,1],[0,2],[1,4],[2,3],[3,4],[2,5],[4,6]], secondary: [[0,5],[1,6]] },
        { cx: 16, cy: 92, sc: 24,
          stars: [{x:0.5,y:0},{x:0.25,y:0.2},{x:0,y:0.4},{x:0.3,y:0.5},{x:0.5,y:0.65},{x:0.75,y:0.8},{x:1,y:1}],
          main: [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6]], secondary: [[2,4]] },
        { cx: 84, cy: 92, sc: 24,
          stars: [{x:0.15,y:0.05},{x:0.4,y:0},{x:0.7,y:0.1},{x:0.9,y:0.3},{x:0.7,y:0.6},{x:0.45,y:0.8},{x:0.2,y:1}],
          main: [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[0,3]], secondary: [[4,6]] },
        { cx: 50, cy: 96, sc: 20,
          stars: [{x:0.5,y:0},{x:0.18,y:0.3},{x:0.5,y:0.45},{x:0.82,y:0.3},{x:0.3,y:0.7},{x:0.5,y:1}],
          main: [[0,1],[1,2],[2,3],[3,4],[4,5]], secondary: [[0,4],[2,5]] },
    ];

    var XL_LIST = ['tf2-medic-removebg-preview','deathmanualsamuel-removebg-preview','tf2-soldier-removebg-preview','zelda-removebg-preview','images__1_-removebg-preview','images__2_-removebg-preview (1)','pokemon','177-1775149_nugget-nugget-kindergarten-removebg-preview','53-534858_doki-doki-literature-club-doki-doki-literature-club-natsuki-chibi-removebg-preview','tf2-sniper-removebg-preview','super-mario','sal_teen_sprite','larry','minecraft-cow'];
    var LG_LIST = ['creeper-removebg-preview','benjamin-redfox','images__3_-removebg-preview','angry-birds-4','pikachu-removebg-preview','eae4c3cc4fb7ff99f192398d49dbd832-removebg-preview','angry-birds-3','among-us-red-removebg-preview','0ffe2dde1178300abe348e0a9ccf0922','terraria-guide-removebg-preview','among-us-blue-removebg-preview','mario-star-removebg-preview','images__2_-removebg-preview'];

    function getSize(name) {
        var l = name.toLowerCase();
        for (var i = 0; i < XL_LIST.length; i++) { if (l.includes(XL_LIST[i])) return 56 + Math.random() * 22; }
        for (var i = 0; i < LG_LIST.length; i++) { if (l.includes(LG_LIST[i])) return 42 + Math.random() * 22; }
        if (l.includes('angry-birds')) return 24 + Math.random() * 14;
        return 30 + Math.random() * 22;
    }

    function createBackgroundStars() {
        var existing = document.querySelectorAll('.bg-star');
        for (var i = 0; i < existing.length; i++) existing[i].remove();
        for (var i = 0; i < 500; i++) {
            var star = document.createElement('div');
            star.className = 'bg-star';
            star.style.left = (0.5 + Math.random() * 99) + '%';
            star.style.top = (0.5 + Math.random() * 99) + '%';
            var s = 0.8 + Math.random() * 2.2;
            star.style.width = s + 'px';
            star.style.height = s + 'px';
            star.style.setProperty('--s-dur', (2 + Math.random() * 6) + 's');
            star.style.setProperty('--s-delay', (Math.random() * 8) + 's');
            star.style.opacity = 0.15 + Math.random() * 0.5;
            document.body.appendChild(star);
        }
    }

    function createCloud(containerEl, x, y, size, dur, delay, idx, prefix) {
        prefix = prefix || 'cg';
        var cloudSvg = document.createElementNS(NS, 'svg');
        cloudSvg.setAttribute('viewBox', '0 0 100 65');
        cloudSvg.classList.add('char-cloud-svg');
        var sz = size * 2.8;
        cloudSvg.style.cssText = 'position:absolute;left:'+x+'%;top:'+y+'%;width:'+sz+'px;height:'+(sz*0.28)+'px;overflow:visible;pointer-events:none;z-index:0;animation:charFloat '+dur+'s ease-in-out infinite;animation-delay:'+delay+'s;filter:drop-shadow(0 3px 8px rgba(0,0,0,0.15));transform:translate(-50%,62%);';
        var defs = document.createElementNS(NS, 'defs');
        var grad = document.createElementNS(NS, 'radialGradient');
        grad.setAttribute('id', prefix + idx);
        grad.setAttribute('cx', '40%'); grad.setAttribute('cy', '30%'); grad.setAttribute('r', '60%');
        var s1 = document.createElementNS(NS, 'stop'); s1.setAttribute('offset', '0%'); s1.setAttribute('stop-color', '#ffffff'); grad.appendChild(s1);
        var s2 = document.createElementNS(NS, 'stop'); s2.setAttribute('offset', '55%'); s2.setAttribute('stop-color', '#f5f5fa'); grad.appendChild(s2);
        var s3 = document.createElementNS(NS, 'stop'); s3.setAttribute('offset', '85%'); s3.setAttribute('stop-color', '#e8e8f0'); grad.appendChild(s3);
        var s4 = document.createElementNS(NS, 'stop'); s4.setAttribute('offset', '100%'); s4.setAttribute('stop-color', '#d5d5e0'); grad.appendChild(s4);
        defs.appendChild(grad);
        cloudSvg.appendChild(defs);
        var p1 = document.createElementNS(NS, 'path');
        p1.setAttribute('d', 'M10,42 Q2,38 5,28 Q3,16 16,14 Q20,4 34,10 Q40,2 50,8 Q56,1 64,8 Q72,2 80,12 Q88,6 90,22 Q96,16 94,30 Q100,36 88,42 Q80,48 66,44 Q54,50 40,44 Q28,48 20,44 Q14,46 10,42 Z');
        p1.setAttribute('fill', 'url(#' + prefix + idx + ')');
        p1.setAttribute('stroke', 'rgba(0,0,0,0.3)');
        p1.setAttribute('stroke-width', '2');
        p1.setAttribute('stroke-linejoin', 'round');
        cloudSvg.appendChild(p1);
        var sh = document.createElementNS(NS, 'path');
        sh.setAttribute('d', 'M10,42 Q2,38 5,28 Q3,16 16,14 Q20,4 34,10 Q40,2 50,8 Q56,1 64,8 Q72,2 80,12 Q88,6 90,22 Q96,16 94,30 Q100,36 88,42 Q80,48 66,44 Q54,50 40,44 Q28,48 20,44 Q14,46 10,42 Z');
        sh.setAttribute('fill', 'none');
        sh.setAttribute('stroke', 'rgba(0,0,0,0.06)');
        sh.setAttribute('stroke-width', '6');
        sh.setAttribute('stroke-linejoin', 'round');
        sh.setAttribute('transform', 'translate(0, 3)');
        cloudSvg.appendChild(sh);
        var hl = document.createElementNS(NS, 'path');
        hl.setAttribute('d', 'M22,14 Q30,8 40,12 Q46,6 54,10 Q62,6 72,10 Q80,7 84,16 Q76,20 66,18 Q56,22 46,18 Q36,20 28,16 Q22,16 22,14 Z');
        hl.setAttribute('fill', 'rgba(255,255,255,0.5)');
        hl.setAttribute('stroke', 'none');
        cloudSvg.appendChild(hl);
        containerEl.appendChild(cloudSvg);
    }

    function drawConstellationLines(svg, con) {
        var starPositionsFull = con.stars.map(function(star) {
            return { x: con.cx + (star.x - 0.5) * con.sc, y: con.cy + (star.y - 0.5) * con.sc };
        });
        for (var i = 0; i < con.main.length; i++) {
            var a = con.main[i][0], b = con.main[i][1];
            if (!starPositionsFull[a] || !starPositionsFull[b]) continue;
            var line = document.createElementNS(NS, 'line');
            line.setAttribute('x1', starPositionsFull[a].x);
            line.setAttribute('y1', starPositionsFull[a].y);
            line.setAttribute('x2', starPositionsFull[b].x);
            line.setAttribute('y2', starPositionsFull[b].y);
            line.setAttribute('stroke', '#9A95FF');
            line.setAttribute('stroke-width', '0.15');
            line.setAttribute('opacity', '0.35');
            line.setAttribute('stroke-linecap', 'round');
            line.style.stroke = '#9A95FF';
            line.style.strokeWidth = '0.15px';
            line.style.opacity = '0.35';
            svg.appendChild(line);
        }
        for (var i = 0; i < con.secondary.length; i++) {
            var a = con.secondary[i][0], b = con.secondary[i][1];
            if (!starPositionsFull[a] || !starPositionsFull[b]) continue;
            var line = document.createElementNS(NS, 'line');
            line.setAttribute('x1', starPositionsFull[a].x);
            line.setAttribute('y1', starPositionsFull[a].y);
            line.setAttribute('x2', starPositionsFull[b].x);
            line.setAttribute('y2', starPositionsFull[b].y);
            line.setAttribute('stroke', '#CECBF6');
            line.setAttribute('stroke-width', '0.07');
            line.setAttribute('opacity', '0.2');
            line.setAttribute('stroke-linecap', 'round');
            line.style.stroke = '#CECBF6';
            line.style.strokeWidth = '0.07px';
            line.style.opacity = '0.2';
            line.classList.add('secondary');
            svg.appendChild(line);
        }
    }

    return {
        CONSTELLATIONS: CONSTELLATIONS,
        getSize: getSize,
        createBackgroundStars: createBackgroundStars,
        createCloud: createCloud,
        drawConstellationLines: drawConstellationLines
    };
})();
