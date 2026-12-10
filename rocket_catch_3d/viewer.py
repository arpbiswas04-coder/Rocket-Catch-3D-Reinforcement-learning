"""CPU 3D projection of MuJoCo geometry; does not require an OpenGL-capable GPU.

Physics comes entirely from MuJoCo. Directional lighting and painter sorting
provide a lightweight visualization without changing the simulation geometry.
"""
import math
import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
import mujoco


class SoftwareViewer:
    WIDTH, HEIGHT, SPLIT = 1360, 820, 1040

    def __init__(self, window=False):
        pygame.font.init()
        self.window = window
        if window:
            pygame.display.init()
            self.surface = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Tower Catch 3D | Single tower / two arms")
        else:
            self.surface = pygame.Surface((self.WIDTH, self.HEIGHT))
        self.font = pygame.font.SysFont("Segoe UI", 18)
        self.small = pygame.font.SysFont("Segoe UI", 14)
        self.tiny = pygame.font.SysFont("Segoe UI", 12)
        self.heading = pygame.font.SysFont("Segoe UI Semibold", 23)
        self.background = pygame.Surface((self.SPLIT, self.HEIGHT))
        for y in range(self.HEIGHT):
            t = y / self.HEIGHT
            color = tuple(int(a*(1-t)+b*t) for a,b in zip((13,23,37), (40,57,71)))
            pygame.draw.line(self.background, color, (0,y), (self.SPLIT,y))
        self.azimuth, self.elevation, self.distance = -55.0, 22.0, 43.0
        self.target = np.array([-1.0, 0.0, 12.5])
        self.dragging = False
        self.panning = False
        self.follow_booster = False
        self._booster_position = np.zeros(3)
        self.meshes = None
        self.controller_label = "SCRIPTED 3D DEMO"
        self.arm_label = "AUTO"
        self.auto_frame = True
        self._framed_episode = None
        self._trail = []
        self._trail_step = -1

    def events(self):
        commands = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                commands.append("quit")
            elif event.type == pygame.KEYDOWN:
                keys = {pygame.K_ESCAPE: "quit", pygame.K_SPACE: "pause", pygame.K_r: "reset",
                        pygame.K_o: "open", pygame.K_c: "close", pygame.K_a: "auto"}
                if event.key in keys:
                    commands.append(keys[event.key])
                elif event.key == pygame.K_1:
                    self.azimuth, self.elevation = -55, 22
                elif event.key == pygame.K_2:
                    self.azimuth, self.elevation = -90, 5
                elif event.key == pygame.K_3:
                    self.azimuth, self.elevation = -90, 89
                elif event.key == pygame.K_f:
                    self.auto_frame = True
                    self.follow_booster = False
                    self._framed_episode = None
                elif event.key == pygame.K_b:
                    self.auto_frame = False
                    self.follow_booster = True
                    self.target = self._booster_position.copy()
                    self.distance = 15.0
                elif event.key == pygame.K_t:
                    self.auto_frame = self.follow_booster = False
                    self.target = np.array([-1., 0., 12.5])
                    self.distance = 35.0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 2, 3):
                if event.pos[0] < self.SPLIT:
                    self.dragging = event.button == 1
                    self.panning = event.button in (2, 3)
                    self.auto_frame = False
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1: self.dragging = False
                if event.button in (2, 3): self.panning = False
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                self.azimuth -= event.rel[0] * 0.4
                self.elevation = float(np.clip(self.elevation + event.rel[1] * 0.3, -89, 89))
            elif event.type == pygame.MOUSEMOTION and self.panning:
                self.pan(*event.rel)
            elif event.type == pygame.MOUSEWHEEL:
                cursor = pygame.mouse.get_pos()
                if cursor[0] < self.SPLIT:
                    self.zoom(event.y, cursor)
        return commands

    def pan(self, dx, dy):
        self.auto_frame = self.follow_booster = False
        _, basis = self._camera()
        self.target += (-dx*basis[0] + dy*basis[1]) * self.distance/950.0

    def zoom(self, steps, cursor):
        """Dolly toward the cursor on the orbit target's depth plane."""
        self.auto_frame = False
        _, basis = self._camera()
        new_distance = float(np.clip(self.distance * math.exp(-.12*steps), .4, 2000))
        if not self.follow_booster:
            offset = ((cursor[0]-self.SPLIT/2)*basis[0] +
                      (self.HEIGHT/2-cursor[1])*basis[1]) * self.distance/950.0
            self.target += offset * (1-new_distance/self.distance)
        self.distance = new_distance

    @staticmethod
    def _clip_near(points, near=.05):
        """Clip a camera-space polygon so close-ups retain intersecting faces."""
        result = []
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            if a[2] >= near: result.append(a)
            if (a[2] >= near) != (b[2] >= near):
                result.append(a + (b-a)*((near-a[2])/(b[2]-a[2])))
        return np.asarray(result)

    @staticmethod
    def _mesh(kind, size):
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                                 [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=float) * size
            return vertices, [[0,3,2,1], [4,5,6,7], [0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7]]
        radius, half = size[0], size[1]
        n = 32
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            rings = [(0.01 * radius, -half-radius), (0.707*radius, -half-0.707*radius),
                     (radius, -half), (radius, half), (0.707*radius, half+0.707*radius), (0.01*radius, half+radius)]
        else:
            rings = [(radius, -half), (radius, half)]
        vertices = np.array([[r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n), z]
                             for r,z in rings for i in range(n)])
        faces = [[j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i]
                 for j in range(len(rings)-1) for i in range(n)]
        faces += [list(range(n-1, -1, -1)), list(range((len(rings)-1)*n, len(rings)*n))]
        return vertices, faces

    def _camera(self):
        az, el = np.radians([self.azimuth, self.elevation])
        eye = self.target + self.distance * np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        forward = self.target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return eye, np.stack([right, up, forward])

    def draw(self, env, paused=False):
        self._booster_position = env.position.copy()
        if self.follow_booster:
            self.target = self._booster_position.copy()
        if env.steps < self._trail_step:
            self._trail = []
            self._framed_episode = None
        if env.steps != self._trail_step:
            self._trail.append(env.position.copy())
            self._trail = self._trail[-3500:]
            self._trail_step = env.steps
        if self.auto_frame and env.stage in ("inbound", "distant"):
            low = np.minimum([-7,-4,0], env.position-5)
            high = np.maximum([4,4,25], env.position+5)
            target = (low+high)/2
            distance = max(43.0, float(np.linalg.norm(high-low))*1.8)
            blend = 1.0 if self._framed_episode is None or env.steps == 0 else .05
            self.target += (target-self.target)*blend
            self.distance += (distance-self.distance)*blend
            self._framed_episode = env.steps
        elif self.auto_frame:
            self.target = np.array([-1., 0., 12.5])
            self.distance = 43.0
        screen = self.surface
        screen.blit(self.background, (0,0))
        eye, basis = self._camera()
        focal = 950.0

        def project(points):
            camera = (np.asarray(points) - eye) @ basis.T
            depths = camera[:, 2]
            xy = camera[:, :2] / np.maximum(depths[:, None], 0.1) * focal
            return np.column_stack([xy[:, 0] + self.SPLIT/2, self.HEIGHT/2 - xy[:, 1]]), depths

        def text(value, x, y, color=(221, 235, 245), font=None):
            screen.blit((font or self.font).render(str(value), True, color), (x, y))

        def clipped_polygon(points):
            camera = (np.asarray(points)-eye) @ basis.T
            if np.max(camera[:,2]) < .05: return None
            if np.min(camera[:,2]) < .05: camera = self._clip_near(camera)
            if len(camera) < 3: return None
            xy = camera[:,:2]/camera[:,2,None]*focal
            return np.c_[xy[:,0]+self.SPLIT/2, self.HEIGHT/2-xy[:,1]], float(camera[:,2].mean())

        screen.set_clip((0, 0, self.SPLIT, self.HEIGHT))
        extent = min(100, max(20, int(self.distance*.35))) if env.stage in ("inbound", "distant") else 20
        floor = clipped_polygon([[-extent,-extent,0], [extent,-extent,0], [extent,extent,0], [-extent,extent,0]])
        if floor is not None: pygame.draw.polygon(screen, (41, 51, 58), floor[0])
        for v in range(-extent, extent+1, extent//10):
            for line in ([[v,-extent,0], [v,extent,0]], [[-extent,v,0], [extent,v,0]]):
                points, depths = project(line)
                if min(depths) > 0.1:
                    pygame.draw.line(screen, (47, 59, 66), points[0], points[1], 1)
        # Painted circular recovery apron; visual only, no collision geometry.
        for radius, color in ((9., (61,70,76)), (8.7, (49,59,66)), (3.8, (112,113,99)), (3.65, (49,59,66))):
            angles = np.linspace(0, 2*math.pi, 80, endpoint=False)
            ring = clipped_polygon(np.c_[radius*np.cos(angles)-1, radius*np.sin(angles), np.full(80,.015)])
            if ring is not None: pygame.draw.polygon(screen, color, ring[0])
        if env.stage in ("inbound", "distant") and len(self._trail) > 1:
            trail, depths = project(self._trail)
            if min(depths) > .1:
                pygame.draw.lines(screen, (46,139,143), False, trail, 2)
        if self.meshes is None:
            self.meshes = {}
            for gid in range(env.model.ngeom):
                kind = env.model.geom_type[gid]
                if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                    self.meshes[gid] = self._mesh(kind, env.model.geom_size[gid])
        polygons = []
        light = np.array([0.3, -0.5, 1.0]); light /= np.linalg.norm(light)
        for gid, (local_vertices, faces) in self.meshes.items():
            rotation = env.data.geom_xmat[gid].reshape(3, 3)
            vertices = local_vertices @ rotation.T + env.data.geom_xpos[gid]
            # Directional ground shadow from the rendered geometry.
            shadow = vertices.copy()
            shadow[:,:2] -= shadow[:,2,None]*light[:2]/light[2]
            shadow[:,2] = .025
            # One convex silhouette per geom, rather than every mesh face.
            pixels, depths = project(shadow)
            if min(depths) > .05:
                hull = self._hull(pixels)
                if len(hull) >= 3: pygame.draw.polygon(screen, (28,37,44), hull)
            rgba = env.model.geom_rgba[gid].copy()
            if gid in env.rails and env.contacts[env.rails.index(gid)]:
                rgba[:3] = [0.20, 0.88, 0.70]
            pixels, depths = project(vertices)
            # Batch lighting math and skip back faces before polygon submission.
            first = np.array([face[:3] for face in faces])
            normals = np.cross(vertices[first[:,1]]-vertices[first[:,0]],
                               vertices[first[:,2]]-vertices[first[:,0]])
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
            centers = np.array([vertices[face].mean(axis=0) for face in faces])
            inward = np.sum(normals*(centers-env.data.geom_xpos[gid]),axis=1)<0
            normals[inward] *= -1
            views = eye-centers
            visible = np.sum(normals*views,axis=1)>0
            views /= np.maximum(np.linalg.norm(views,axis=1,keepdims=True),1e-10)
            halves = views+light
            halves /= np.maximum(np.linalg.norm(halves,axis=1,keepdims=True),1e-10)
            diffuse = np.maximum(0,normals @ light)
            specular = np.maximum(0,np.sum(normals*halves,axis=1))**28
            colors = np.clip(rgba[:3]*255*(.35+.65*diffuse[:,None]) +
                             specular[:,None]*(100 if gid in env.rocket_geoms else 28),0,255).astype(int)
            for index, face in enumerate(faces):
                if not visible[index]: continue
                face_depths = depths[face]
                if face_depths.min() >= .1:
                    polygons.append((float(face_depths.mean()),pixels[face],colors[index]))
                else:
                    clipped = clipped_polygon(vertices[face])
                    if clipped is not None: polygons.append((clipped[1],clipped[0],colors[index]))
        for throttle, engine in zip(env.throttles, env.ENGINE_POINTS):
            if throttle < 0.015:
                continue
            base = env.position + env.rotation @ (engine + [0, 0, -0.4])
            flicker = 1 + .08*math.sin(env.elapsed*47 + engine[0]*13)
            for width, length, color in ((.23,1.,[235,111,40]), (.15,.72,[255,195,91]), (.075,.4,[240,245,255])):
                tip = base - env.thrust_direction_world * (0.6 + 3.2*throttle)*length*flicker
                for axis in (env.rotation[:, 0], env.rotation[:, 1]):
                    clipped = clipped_polygon([base-axis*width, base+axis*width, tip])
                    if clipped is not None:
                        polygons.append((clipped[1], clipped[0], np.array(color)))
        for _, points, color in sorted(polygons, key=lambda item: item[0], reverse=True):
            pygame.draw.polygon(screen, tuple(color), points)
            pygame.draw.aalines(screen, tuple(color), True, points)
        self._draw_forces(env, basis)
        screen.set_clip(None)
        self._draw_panel(env, paused)
        if self.window:
            pygame.display.flip()
        return np.transpose(pygame.surfarray.array3d(screen), (1,0,2)).copy()

    def _draw_forces(self, env, basis):
        screen = self.surface
        pygame.draw.rect(screen, (15,25,40), (16,16,292,142), border_radius=8)
        def label(value, x, y, color=(190,210,224)):
            screen.blit(self.small.render(value, True, color), (x,y))
        label("THRUST", 30, 26)
        colors = [(255,173,75), (65,224,184), (117,173,255)]
        direction = env.thrust_direction_world
        for i, throttle in enumerate(env.throttles):
            center = np.array([63+i*94, 87.])
            # Camera-aligned compass: +Z up in the world, with X/Y for context.
            for axis, name in zip(np.eye(3), ("X","Y","Z")):
                v = basis @ axis
                end = center + np.array([v[0],-v[1]])*27
                pygame.draw.line(screen, (60,78,96), center, end, 1)
                label(name, int(end[0]), int(end[1]), (105,130,150))
            v = basis @ direction
            delta = np.array([v[0],-v[1]])*45*float(throttle)
            end = center+delta
            pygame.draw.circle(screen, colors[i], center.astype(int), 3)
            if np.linalg.norm(delta) > 2:
                pygame.draw.line(screen, colors[i], center, end, 3)
                unit = delta/np.linalg.norm(delta)
                side = np.array([-unit[1],unit[0]])
                pygame.draw.polygon(screen, colors[i], [end, end-7*unit+4*side, end-7*unit-4*side])
            label(f"E{i+1} {throttle:.0%}", 34+i*94, 130, colors[i])

    def _draw_panel(self, env, paused):
        screen = self.surface
        x = self.SPLIT+20
        muted, ink, accent = (133,153,170), (226,234,240), (92,213,187)
        pygame.draw.rect(screen, (13,22,33), (self.SPLIT,0,320,self.HEIGHT))
        pygame.draw.line(screen, (43,57,70), (self.SPLIT,0), (self.SPLIT,self.HEIGHT))
        def label(value, px, py, color=ink, font=None, right=False):
            rendered = (font or self.small).render(str(value), True, color)
            screen.blit(rendered, (px-rendered.get_width() if right else px, py))
        def card(rect):
            pygame.draw.rect(screen, (22,34,47), rect, border_radius=8)
            pygame.draw.rect(screen, (39,54,68), rect, 1, border_radius=8)
        label("Flight monitor", x, 22, font=self.heading)
        mode = "AI PILOT" if "LEARNED" in self.controller_label else "REFERENCE" if "REFERENCE" in self.controller_label else "DEMO"
        label(mode, x+280, 29, muted, self.tiny, right=True)
        status = "Caught" if env._info()["is_success"] else "Flight ended" if env.failure else "Supported" if env.contacts.any() else "Ascending" if env.velocity[2] > .15 else "Descending"
        if paused: status = "Paused / " + status
        card((x,66,280,44))
        color = (245,129,119) if env.failure else accent
        pygame.draw.circle(screen, color, (x+17,88), 4)
        label(status, x+31,77,color,self.font)
        p, v = env.position, env.velocity
        tilt = math.degrees(math.acos(float(np.clip(env.rotation[2,2],-1,1))))
        rows = [("Elapsed", f"{env.elapsed:.1f} s"), ("Height to catch", f"{p[2]-env.REST_Z:+.2f} m"),
                ("Horizontal X / Y", f"{p[0]:+.1f} / {p[1]:+.1f} m"), ("Vertical speed", f"{v[2]:+.2f} m/s"),
                ("Tilt", f"{tilt:.2f}°")]
        for i,(name,value) in enumerate(rows):
            y=129+i*30
            label(name,x,y,muted)
            label(value,x+280,y,right=True)
            pygame.draw.line(screen,(29,43,56),(x,y+24),(x+280,y+24))
        label("CATCH ARMS", x, 294, muted, self.tiny)
        label(self.arm_label, x+280,294,accent,self.tiny,right=True)
        for i,name in enumerate(("LEFT","RIGHT")):
            px=x+i*145
            card((px,317,135,58))
            label(name,px+12,324,muted,self.tiny)
            label(f"{math.degrees(env.data.qpos[env.hinge_q[i]]):.1f}°",px+12,345)
            label("Held" if env.contacts[i] else "Clear",px+122,347,accent if env.contacts[i] else muted,self.tiny,right=True)
        label("Capture hold", x,389,muted)
        label(f"{min(env.hold,1):.1f} / 1.0 s",x+280,389,right=True)
        pygame.draw.rect(screen,(33,48,62),(x,413,280,3),border_radius=1)
        pygame.draw.rect(screen,accent,(x,413,int(280*min(env.hold,1)),3),border_radius=1)
        label("ENGINES",x,438,muted,self.tiny)
        for i, throttle in enumerate(env.throttles):
            y=465+i*29
            color=((255,173,75),(65,224,184),(117,173,255))[i]
            label(f"E{i+1}",x,y-5,color)
            pygame.draw.rect(screen,(33,48,62),(x+32,y,194,8),border_radius=4)
            if throttle > 0: pygame.draw.rect(screen,color,(x+32,y,max(1,round(194*throttle)),8),border_radius=4)
            label(f"{throttle:.0%}",x+280,y-5,right=True)
        label("CONTROLS",x,559,muted,self.tiny)
        bindings = [("Drag","Orbit"),("R-drag","Pan"),("Wheel","Zoom"),("B","Follow"),
                    ("T","Tower"),("F","Fit scene"),("Space","Pause"),("R","Restart"),
                    ("O / C","Arms"),("A","Auto arms"),("1 / 2 / 3","Views"),("Esc","Exit")]
        for i,(key,action) in enumerate(bindings):
            px,py=x+(i%2)*145,584+(i//2)*36
            card((px,py,135,30))
            pygame.draw.rect(screen,(37,53,68),(px+5,py+5,55,20),border_radius=4)
            # Center key text within its keycap.
            key_surface=self.tiny.render(key,True,ink)
            pygame.draw.rect(screen,(37,53,68),(px+5,py+5,55,20),border_radius=4)
            screen.blit(key_surface,(px+32-key_surface.get_width()/2,py+6))
            label(action,px+67,py+6,muted,self.tiny)

    @staticmethod
    def _hull(points):
        points = sorted(set(map(tuple, points)))
        if len(points) < 3: return points
        def cross(a,b,c):
            return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        halves = []
        for order in (points, reversed(points)):
            half = []
            for point in order:
                while len(half) > 1 and cross(half[-2],half[-1],point) <= 0: half.pop()
                half.append(point)
            halves.extend(half[:-1])
        return halves

    def close(self):
        if self.window:
            pygame.display.quit()
