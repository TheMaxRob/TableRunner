from Box2D import b2ContactListener

class CollisionListener(b2ContactListener):
    def __init__(self):
        b2ContactListener.__init__(self)
        self.hit_pairs = []

    def BeginContact(self, contact):
        a = contact.fixtureA.body.userData
        b = contact.fixtureB.body.userData
        self.hit_pairs.append((a, b))

        self.hit_pairs.append((a, b))