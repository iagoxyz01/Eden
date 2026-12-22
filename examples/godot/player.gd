extends CharacterBody2D
## Four-direction movement for a SpriteForge character. Expects a child named "Sprite".

@export var speed := 80.0

@onready var sprite: AnimatedSprite2D = $Sprite
var facing := "S"


func _physics_process(_delta: float) -> void:
	var input := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
	velocity = input * speed
	move_and_slide()
	if input != Vector2.ZERO:
		if absf(input.x) > absf(input.y):
			facing = "E" if input.x > 0 else "W"
		else:
			facing = "S" if input.y > 0 else "N"
	var clip := ("walk_" if input != Vector2.ZERO else "idle_") + facing
	if sprite.animation != clip:
		sprite.play(clip)
