from Box2D import b2ContactListener

class AlwaysBounceListener(b2ContactListener):
    def PreSolve(self, contact, old_manifold):
        """Called just before Box2D resolves a collision."""

        # Get both fixtures
        fixA = contact.fixtureA
        fixB = contact.fixtureB

        # Determine userData labels for easy filtering
        labelA = getattr(fixA.body, "userData", None)
        labelB = getattr(fixB.body, "userData", None)

        # Skip pocket sensors or anything you don’t want to bounce
        if any(isinstance(lbl, str) and "pocket" in lbl for lbl in (labelA, labelB)):
            return

        # --- Force contact properties ---
        # Make contact perfectly bouncy and frictionless
        contact.restitution = max(fixA.restitution, fixB.restitution, 0.95)
        contact.friction = 0.0
