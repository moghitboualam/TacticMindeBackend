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
@Table(name = "scout_players")
public class ScoutPlayer {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private String name;

    private Integer age;

    private String club;

    @Column(nullable = false)
    private String position;

    private String nationality;

    private Integer rating;

    private Integer adaptability; // out of 100

    private Integer speed; // out of 100

    private Integer endurance; // out of 100

    @Column(name = "market_value")
    private Double marketValue; // in millions

    private Boolean trending; // Is this player currently trending/hot
}
