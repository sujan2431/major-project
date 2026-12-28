// =============================================================================
//  lung3d.js — Interactive 3D Holographic Lung Hero & Subtle 3D Card Tilt
//  Illustration only: procedural Three.js scene in dark blue/cyan theme.
// =============================================================================

(function () {
  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  function initHoverTilt() {
    if (reducedMotionQuery.matches) return;
    if (!window.matchMedia('(hover: hover)').matches) return;

    const cards = document.querySelectorAll('.input-card, .result-card');
    cards.forEach((card) => {
      card.addEventListener('mousemove', (e) => {
        if (reducedMotionQuery.matches) return;
        const rect = card.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width - 0.5;
        const y = (e.clientY - rect.top) / rect.height - 0.5;
        const rotateY = x * 6;
        const rotateX = -y * 6;
        card.style.transform = `perspective(1000px) rotateX(${rotateX.toFixed(2)}deg) rotateY(${rotateY.toFixed(2)}deg) translateZ(6px)`;
      });

      card.addEventListener('mouseleave', () => {
        card.style.transform = '';
      });
    });

    const buttons = document.querySelectorAll('.btn');
    buttons.forEach((btn) => {
      btn.addEventListener('mousemove', (e) => {
        if (reducedMotionQuery.matches) return;
        const rect = btn.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width - 0.5;
        const y = (e.clientY - rect.top) / rect.height - 0.5;
        btn.style.transform = `perspective(600px) translateY(-2px) rotateX(${(-y * 6).toFixed(2)}deg) rotateY(${(x * 6).toFixed(2)}deg)`;
      });

      btn.addEventListener('mouseleave', () => {
        btn.style.transform = '';
      });
    });
  }

  function createGlowTexture() {
    const c = document.createElement('canvas');
    c.width = 64;
    c.height = 64;
    const ctx = c.getContext('2d');
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    grad.addColorStop(0.28, 'rgba(125, 211, 252, 0.85)');
    grad.addColorStop(0.6, 'rgba(6, 182, 212, 0.28)');
    grad.addColorStop(1, 'rgba(6, 182, 212, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }

  function buildLungParticles() {
    const positions = [];
    const colors = [];
    const cBlue = new THREE.Color('#3b82f6');
    const cCyan = new THREE.Color('#06b6d4');
    const cLight = new THREE.Color('#7dd3fc');

    function pushPoint(x, y, z, colorMix) {
      positions.push(x, y, z);
      const col = new THREE.Color().copy(cBlue).lerp(cCyan, colorMix);
      if (colorMix > 0.78) col.lerp(cLight, 0.45);
      colors.push(col.r, col.g, col.b);
    }

    // Left & right lung lobes via rejection sampling
    const totalPerLung = 1850;
    for (const side of [-1, 1]) {
      let count = 0;
      let attempts = 0;
      while (count < totalPerLung && attempts < 24000) {
        attempts++;
        const u = Math.random() * 2 - 1;
        const v = Math.random() * 2 - 1;
        const w = Math.random() * 2 - 1;

        const taper = 1.0 - 0.42 * Math.max(0, v);
        const rx = u / taper;
        const rz = w / (0.85 + 0.15 * (1 - v));
        const r2 = rx * rx + v * v + rz * rz;
        if (r2 > 1.0) continue;
        if (r2 < 0.55 && Math.random() < 0.55) continue;

        // Cardiac notch on left lung
        if (side === -1 && u > 0.15 && v < -0.1 && v > -0.75) {
          const notchDist = (u - 0.15) * (u - 0.15) + (v + 0.38) * (v + 0.38);
          if (notchDist < 0.16) continue;
        }

        const x = side * 1.04 + u * (side === -1 ? 0.78 : 0.84);
        const y = v * 1.38 - 0.12 + (v < -0.6 ? -0.08 * Math.abs(u) : 0);
        const z = w * 0.72;

        const mix = Math.min(1, Math.max(0, r2 * 0.65 + Math.random() * 0.35));
        pushPoint(x, y, z, mix);
        count++;
      }
    }

    // Trachea
    for (let i = 0; i < 240; i++) {
      const t = i / 240;
      const angle = Math.random() * Math.PI * 2;
      const rad = 0.11 + Math.random() * 0.04;
      pushPoint(Math.cos(angle) * rad, 0.72 + t * 0.95, Math.sin(angle) * rad, 0.92);
    }

    // Mainstem bronchi
    for (const side of [-1, 1]) {
      for (let i = 0; i < 140; i++) {
        const t = i / 140;
        const x = side * (0.08 + t * 0.72) + (Math.random() - 0.5) * 0.1;
        const y = 0.72 - t * 0.42 + (Math.random() - 0.5) * 0.1;
        const z = (Math.random() - 0.5) * 0.12;
        pushPoint(x, y, z, 0.88);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

    const material = new THREE.PointsMaterial({
      size: 0.078,
      map: createGlowTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    return new THREE.Points(geometry, material);
  }

  function buildOrbitalRings() {
    const group = new THREE.Group();
    const ringConfigs = [
      { r: 2.05, tube: 0.012, color: 0x22d3ee, opacity: 0.35, rx: 1.25, ry: 0.25 },
      { r: 2.32, tube: 0.01, color: 0x3b82f6, opacity: 0.28, rx: 1.05, ry: -0.55 },
    ];
    ringConfigs.forEach((cfg) => {
      const geo = new THREE.TorusGeometry(cfg.r, cfg.tube, 8, 96);
      const mat = new THREE.MeshBasicMaterial({
        color: cfg.color,
        transparent: true,
        opacity: cfg.opacity,
      });
      const ring = new THREE.Mesh(geo, mat);
      ring.rotation.set(cfg.rx, cfg.ry, 0);
      group.add(ring);
    });
    return group;
  }

  function init3DLungHero() {
    const canvas = document.getElementById('lung-3d-canvas');
    const container = document.getElementById('hero-3d-container');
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
    camera.position.set(0, 0.08, 5.7);

    const lungGroup = new THREE.Group();
    const lungs = buildLungParticles();
    const rings = buildOrbitalRings();
    lungGroup.add(lungs);
    lungGroup.add(rings);
    scene.add(lungGroup);

    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    let velX = 0;
    let velY = 0;
    let animId = null;

    function resize() {
      const width = container.clientWidth;
      const height = container.clientHeight;
      if (width === 0 || height === 0) return;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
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
      lungGroup.rotation.y += velY;
      lungGroup.rotation.x = Math.max(-0.7, Math.min(0.7, lungGroup.rotation.x + velX));

      if (reducedMotionQuery.matches) {
        renderer.render(scene, camera);
      }
    });

    function stopDrag() {
      isDragging = false;
    }
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('pointercancel', stopDrag);

    const clock = new THREE.Clock();

    function animate() {
      animId = requestAnimationFrame(animate);
      if (container.offsetParent === null) return;

      if (!isDragging) {
        lungGroup.rotation.y += 0.0034 + velY * 0.25;
        lungGroup.rotation.x = Math.max(-0.7, Math.min(0.7, lungGroup.rotation.x + velX * 0.25));
        velX *= 0.92;
        velY *= 0.92;
      }

      rings.rotation.z += 0.0022;
      const t = clock.getElapsedTime();
      const pulse = 1 + Math.sin(t * 1.4) * 0.026;
      lungs.scale.set(pulse, pulse, pulse);

      renderer.render(scene, camera);
    }

    function updateMotionMode() {
      if (reducedMotionQuery.matches) {
        if (animId !== null) {
          cancelAnimationFrame(animId);
          animId = null;
        }
        lungs.scale.set(1, 1, 1);
        renderer.render(scene, camera);
      } else if (animId === null) {
        animate();
      }
    }

    window.addEventListener('resize', resize);
    if (reducedMotionQuery.addEventListener) {
      reducedMotionQuery.addEventListener('change', updateMotionMode);
    }

    resize();
    updateMotionMode();
  }

  document.addEventListener('DOMContentLoaded', () => {
    initHoverTilt();
    init3DLungHero();
  });
})();
