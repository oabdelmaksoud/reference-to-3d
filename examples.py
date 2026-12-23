"""Three independent modeling studies. Coordinates are in metres, Z up."""
import bpy as b
from math import pi, sin, cos

def finish(name, color, metal=0, rough=.42):
    obj = b.context.object
    obj.name = name
    if color not in b.data.materials:
        mat = b.data.materials.new(color)
        mat.use_nodes = True
        inputs = mat.node_tree.nodes.get("Principled BSDF").inputs
        rgb = [(v/255)**2.2 for v in bytes.fromhex(color)]
        inputs["Base Color"].default_value = (*rgb, 1)
        inputs["Metallic"].default_value = metal
        inputs["Roughness"].default_value = rough
    obj.data.materials.append(b.data.materials[color])
    b.ops.object.shade_smooth_by_angle()
    return obj

def oval(name, pos, radii, color):
    b.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=40, location=pos)
    obj = finish(name,color)
    obj.scale = radii
    return obj

def box(name, pos, dims, edge, color, metal=0):
    b.ops.mesh.primitive_cube_add(size=1,location=pos)
    obj = finish(name,color,metal)
    obj.dimensions = dims
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel = obj.modifiers.new("Fillet","BEVEL")
    bevel.width, bevel.segments = edge, 6
    obj.modifiers.new("Normals","WEIGHTED_NORMAL")
    return obj

def dial(name, pos, radius, depth, color, metal=0):
    b.ops.mesh.primitive_cylinder_add(vertices=80,radius=radius,depth=depth,
                                     location=pos,rotation=(pi/2,0,0))
    obj = finish(name,color,metal)
    bevel = obj.modifiers.new("Lip","BEVEL")
    bevel.width, bevel.segments = min(depth,radius)*.12, 4
    return obj

def radio():
    box("Enamel",(0,0,.112),(.34,.13,.20),.026,"126866")
    for i in (-1,1):
        box("Foot",(.113*i,0,.009),(.046,.085,.018),.006,"22252a")
        box("Mount",(.102*i,0,.226),(.015,.022,.058),.005,"d4a15a",.75)
    box("Grip",(0,0,.253),(.22,.028,.022),.009,"502824")
    dial("Trim",(-.062,-.065,.111),.084,.012,"d4a15a",.75)
    dial("Cloth",(-.062,-.073,.111),.077,.006,"242329")
    for i in range(-9,10):
        z = .008*i
        box("Slat",(-.062,-.078,.111+z),(2*(.077**2-z*z)**.5,.005,.003),
            .0014,"eed9ac")
    box("Tuner",(.084,-.066,.155),(.116,.01,.045),.005,"f6e6ba")
    for i in range(21):
        box("Tick",(.034+i*.005,-.072,.16),(.001,.002,.016 if i%5==0 else .008),
            .0003,"22252a")
    box("Needle",(.096,-.074,.155),(.002,.002,.034),.0005,"cc4119")
    for x in (.053,.115):
        dial("Knob",(x,-.075,.082),.024,.023,"d4a15a",.75)
        dial("Inset",(x,-.087,.082),.019,.004,"502824")
        box("Index",(x,-.09,.095),(.002,.002,.01),.0005,"eed9ac")

def bird():
    for i in (-1,1):
        oval("Foot",(.042*i,-.028,.016),(.034,.053,.016),"e67c22")
    oval("Body",(0,0,.108),(.096,.082,.099),"263e55")
    oval("Belly",(0,-.03,.102),(.082,.065,.087),"fff1cc")
    oval("Head",(0,-.012,.206),(.103,.085,.089),"263e55")
    for i in (-1,1):
        oval("Wing",(.091*i,0,.113),(.026,.052,.071),"35617a").rotation_euler.x=.45
        oval("Cheek",(.038*i,-.078,.204),(.048,.029,.049),"fff1cc")
        oval("Eye",(.039*i,-.105,.212),(.011,.008,.014),"191524")
        oval("Glint",(.039*i-.003,-.112,.217),(.003,)*3,"ffffff")
    oval("Bill",(0,-.108,.19),(.025,.027,.012),"e67c22")

def vessel():
    # Trace the outer wall, lip and cavity in a single closed section.
    profile = [(.052,0),(.058,.004),(.06,.014),(.085,.06),(.093,.095),
               (.091,.125),(.077,.15),(.042,.182),(.035,.2),(.035,.235),
               (.04,.24),(.04,.247),(.031,.247),(.029,.24),(.029,.195),
               (.038,.176),(.071,.145),(.084,.121),(.085,.096),(.078,.065),
               (.052,.017),(.047,.009)]
    verts, faces = [], []
    n = 128
    for j,(r,z) in enumerate(profile):
        for i in range(n):
            a = i*2*pi/n
            radius = r*(1+.032*cos(28*a+z*9)) if .015<z<.18 else r
            verts.append((radius*cos(a),radius*sin(a),z))
            if j:
                k = j*n+i
                h = j*n+(i+1)%n
                faces.append((k-n,h-n,h,k))
    faces.extend([tuple(reversed(range(n))),tuple(range(len(verts)-n,len(verts)))])
    mesh = b.data.meshes.new("Turned")
    mesh.from_pydata(verts,[],faces)
    obj = b.data.objects.new("Fluted vessel",mesh)
    b.context.collection.objects.link(obj)
    b.context.view_layer.objects.active = obj
    obj.select_set(True)
    finish(obj.name,"bc502b",rough=.26)
    obj.modifiers.new("Glaze","SUBSURF").levels = 2

def build(subject):
    {"radio":radio, "bird":bird, "vessel":vessel}[subject]()
