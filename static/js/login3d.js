// =============================================================================
//  login3d.js — Distinct 3D DNA Double-Helix & Neural Lattice Core (Login Page)
//  Illustration only: procedural Three.js scene different from Dashboard lungs.
// =============================================================================

(function () {
  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  function initCardTilt() {
    if (reducedMotionQuery.matches) return;
    if (!window.matchMedia('(hover: hover)').matches) return;

    const card = document.querySelector('.login-card');
    if (!card) return;

    card.addEventListener('mousemove', (e) => {
      if (reducedMotionQuery.matches) return;
      const rect = card.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width - 0.5;
      const y = (e.clientY - rect.top) / rect.height - 0.5;
      card.style.transform = `perspective(1000px) rotateX(${(-y * 5.5).toFixed(2)}deg) rotateY(${(x * 5.5).toFixed(2)}deg) translateZ(6px)`;
    });

    card.addEventListener('mouseleave', () => {
      card.style.transform = '';
    });
  }

  function createGlowTexture() {
    const c = document.createElement('canvas');
    c.width = 64;
    c.height = 64;
    const ctx = c.getContext('2d');
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    grad.addColorStop(0.32, 'rgba(167, 139, 250, 0.85)');
    grad.addColorStop(0.65, 'rgba(56, 189, 248, 0.25)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }

  function buildDNAAndCore() {
    const group = new THREE.Group();
    const glowTex = createGlowTexture();

    // 1. Wireframe geodesic AI security core around the helix
    const icoGeo = new THREE.IcosahedronGeometry(2.15, 1);
    const wireGeo = new THREE.WireframeGeometry(icoGeo);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x6366f1,
      transparent: true,
      opacity: 0.24,
    });
    const shell = new THREE.LineSegments(wireGeo, wireMat);
    group.add(shell);

    // 2. DNA Double-Helix strands + connecting base-pair rungs
    const strandPositions = [];
    const strandColors = [];
    const rungPositions = [];
    const cCyan = new THREE.Color('#22d3ee');
    const cViolet = new THREE.Color('#a78bfa');
    const cBlue = new THREE.Color('#3b82f6');

    const pairs = 28;
    const height = 3.6;
    const radius = 0.82;
    const turns = 2.1;

    for (let i = 0; i < pairs; i++) {
      const t = i / (pairs - 1);
      const y = (t - 0.5) * height;
      const angle = t * Math.PI * 2 * turns;

      const x1 = Math.cos(angle) * radius;
      const z1 = Math.sin(angle) * radius;
      const x2 = Math.cos(angle + Math.PI) * radius;
      const z2 = Math.sin(angle + Math.PI) * radius;

      // Strand 1 node
      strandPositions.push(x1, y, z1);
      const col1 = new THREE.Color().copy(cCyan).lerp(cBlue, t);
      strandColors.push(col1.r, col1.g, col1.b);

      // Strand 2 node
      strandPositions.push(x2, y, z2);
      const col2 = new THREE.Color().copy(cViolet).lerp(cCyan, t);
      strandColors.push(col2.r, col2.g, col2.b);

      // Base-pair rung connecting the two strands
      rungPositions.push(x1, y, z1, x2, y, z2);
    }

    const nodeGeo = new THREE.BufferGeometry();
    nodeGeo.setAttribute('position', new THREE.Float32BufferAttribute(strandPositions, 3));
    nodeGeo.setAttribute('color', new THREE.Float32BufferAttribute(strandColors, 3));
    const nodeMat = new THREE.PointsMaterial({
      size: 0.24,
      map: glowTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.96,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    group.add(new THREE.Points(nodeGeo, nodeMat));

    const rungGeo = new THREE.BufferGeometry();
    rungGeo.setAttribute('position', new THREE.Float32BufferAttribute(rungPositions, 3));
    const rungMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.42,
    });
    group.add(new THREE.LineSegments(rungGeo, rungMat));

    // 3. Ambient floating particle dust around the structure
    const dustPos = [];
    for (let i = 0; i < 220; i++) {
      const r = 1.9 + Math.random() * 1.45;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      dustPos.push(
        r * Math.sin(phi) * Math.cos(theta),
        r * Math.cos(phi),
        r * Math.sin(phi) * Math.sin(theta)
      );
    }
    const dustGeo = new THREE.BufferGeometry();
    dustGeo.setAttribute('position', new THREE.Float32BufferAttribute(dustPos, 3));
    const dustMat = new THREE.PointsMaterial({
      size: 0.085,
      map: glowTex,
      color: 0x93c5fd,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    group.add(new THREE.Points(dustGeo, dustMat));

    group.rotation.z = 0.28;
    return { group, shell };
  }

  function initLogin3D() {
    const canvas = document.getElementById('login-3d-canvas');
    const container = document.getElementById('login-3d-showcase');
    if (!canvas || !container || typeof THREE === 'undefined') return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    } catch (e) {
      container.style.display = 'none';
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
    camera.position.set(0, 0, 6.2);

    const { group, shell } = buildDNAAndCore();
    scene.add(group);

    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    let velX = 0;
    let velY = 0;
    let animId = null;

    function resize() {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w === 0 || h === 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      renderer.render(scene, camera);
    }

    canvas.addEventListener('pointerdown', (e) => {
      isDragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
      velX = 0;
      velY = 0;
      if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
    });

    window.addEventListener('pointermove', (e) => {
      if (!isDragging) return;
      const dx = e.clientX - prevX;
      const dy = e.clientY - prevY;
      prevX = e.clientX;
      prevY = e.clientY;
      velY = dx * 0.008;
      velX = dy * 0.008;
      group.rotation.y += velY;
      group.rotation.x = Math.max(-0.85, Math.min(0.85, group.rotation.x + velX));
      if (reducedMotionQuery.matches) renderer.render(scene, camera);
    });

    function stopDrag() {
      isDragging = false;
    }
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('pointercancel', stopDrag);

    function animate() {
      animId = requestAnimationFrame(animate);
      if (container.offsetParent === null) return;
      if (!isDragging) {
        group.rotation.y += 0.005 + velY * 0.25;
        group.rotation.x = Math.max(-0.85, Math.min(0.85, group.rotation.x + velX * 0.25));
        velX *= 0.92;
        velY *= 0.92;
      }
      shell.rotation.y -= 0.003;
      shell.rotation.x += 0.0015;
      renderer.render(scene, camera);
    }

    function updateMotion() {
      if (reducedMotionQuery.matches) {
        if (animId !== null) {
          cancelAnimationFrame(animId);
          animId = null;
        }
        renderer.render(scene, camera);
      } else if (animId === null) {
        animate();
      }
    }

    window.addEventListener('resize', resize);
    if (reducedMotionQuery.addEventListener) {
      reducedMotionQuery.addEventListener('change', updateMotion);
    }

    resize();
    updateMotion();
  }

  document.addEventListener('DOMContentLoaded', () => {
    initCardTilt();
    initLogin3D();
  });
})();
