package com.tactimind.model;

import jakarta.persistence.*;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@Entity
@Table(name = "players")
public class Player {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private String name;

    @Column(nullable = false)
    private String position; // e.g., "FW", "MF", "DF", "GK"

    @Column(nullable = false)
    private Integer rating;

    @Column(name = "pos_x")
    private Double x;

    @Column(name = "pos_y")
    private Double y;

    @Column(nullable = false)
    @Builder.Default
    private Boolean locked = false;

    private Integer synergy; // Optional synergy score with nearby players
    
    private String club;
    
    private Integer age;
    
    private String nationality;
}
